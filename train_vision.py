import argparse
import json
import math
import os
import random
import signal
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from dataset import load_mega_mix_fast_tensors
from model import EMA
from text_dataset import build_enriched_captions_for_megamix, load_flickr30k_fast
from text_model import SimpleTextTokenizer
from vision_model import LittleVisionNet, VisionConfig, make_vision_config

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
LOG_PATH = OUTPUT_DIR / "training_log.json"

STOP_REQUESTED = False


def _handle_stop_signal(signum, frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\n[LittleDiff-Vision] Stop signal received. Finishing current step and saving...", flush=True)


def _safe_replace(src: Path, dst: Path, retries: int = 20, delay: float = 0.25) -> None:
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def save_checkpoint_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    _safe_replace(tmp_path, path)


def write_training_log(log_data: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LOG_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)
    _safe_replace(tmp, LOG_PATH)


def get_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def load_vision_corpus(
    data_dir: Optional[str],
    image_size: int = 64,
    flickr_shards: int = 4,
    flickr_boost: int = 4,
) -> Tuple[torch.Tensor, List[List[str]], torch.Tensor, torch.Tensor, List[str]]:
    fl_imgs, fl_caps = load_flickr30k_fast(data_dir=data_dir, image_size=image_size, num_shards=flickr_shards)
    mega_imgs, mega_lbls, mega_names = load_mega_mix_fast_tensors(data_dir=data_dir, image_size=image_size)
    mega_caps = build_enriched_captions_for_megamix(mega_imgs, mega_lbls, mega_names)

    n_fl = fl_imgs.shape[0]
    n_mega = mega_imgs.shape[0]
    fl_cls = torch.full((n_fl,), -100, dtype=torch.long)
    fl_style = torch.zeros((n_fl,), dtype=torch.long)

    sketch_ids = {idx for idx, name in enumerate(mega_names) if name.startswith("sketch:")}
    mega_style = torch.tensor(
        [1 if int(lbl) in sketch_ids else 0 for lbl in mega_lbls.tolist()],
        dtype=torch.long,
    )

    fl_b = max(1, int(flickr_boost))
    all_imgs = torch.cat([fl_imgs] * fl_b + [mega_imgs], dim=0).contiguous()
    all_cls = torch.cat([fl_cls] * fl_b + [mega_lbls.long()], dim=0).contiguous()
    all_style = torch.cat([fl_style] * fl_b + [mega_style], dim=0).contiguous()

    all_caps: List[List[str]] = []
    for _ in range(fl_b):
        all_caps.extend(fl_caps)
    all_caps.extend(mega_caps)

    print(
        f"[LittleDiff-Vision] Corpus ready: {all_imgs.shape[0]:,} slots "
        f"({n_fl:,} Flickr30k x{fl_b} + {n_mega:,} MegaMix across {len(mega_names)} classes)",
        flush=True,
    )
    return all_imgs, all_caps, all_cls, all_style, mega_names


def pretokenize_all(
    all_caps: List[List[str]],
    tokenizer: SimpleTextTokenizer,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(all_caps)
    offsets = torch.empty(n, dtype=torch.int64)
    counts = torch.empty(n, dtype=torch.int32)
    flat_caps: List[str] = []
    pos = 0
    for i, c_list in enumerate(all_caps):
        offsets[i] = pos
        counts[i] = len(c_list)
        flat_caps.extend(c_list)
        pos += len(c_list)
    total = len(flat_caps)
    ids = torch.full((total, tokenizer.max_len), tokenizer.pad_id, dtype=torch.int32)
    for i, text in enumerate(flat_caps):
        ids[i] = torch.tensor(tokenizer.encode(text), dtype=torch.int32)
    mask = ids != tokenizer.pad_id
    return ids, mask, offsets, counts


def train_vision(args: argparse.Namespace) -> None:
    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    use_bf16_pure = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_amp_fp16 = device.type == "cuda" and not use_bf16_pure

    all_imgs, all_caps, all_cls, all_style, class_names = load_vision_corpus(
        data_dir=args.data_dir,
        image_size=args.image_size,
        flickr_shards=args.flickr_shards,
        flickr_boost=args.flickr_boost,
    )

    save_name = args.save_name.strip() if args.save_name.strip() else f"vision_describer_{args.image_size}px.pt"
    primary_ckpt_path = CHECKPOINT_DIR / save_name

    resume_path: Optional[Path] = None
    if args.resume and args.resume.lower() != "none":
        if args.resume.lower() == "latest":
            if primary_ckpt_path.exists():
                resume_path = primary_ckpt_path
        else:
            cand = Path(args.resume)
            if cand.exists():
                resume_path = cand

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")
    history: List[dict] = []
    ckpt_loaded = None

    if resume_path is not None:
        print(f"[LittleDiff-Vision] Resuming from {resume_path}", flush=True)
        ckpt_loaded = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = VisionConfig.from_dict(ckpt_loaded["config"])
        tokenizer = SimpleTextTokenizer.from_dict(ckpt_loaded["tokenizer"])
        start_epoch = int(ckpt_loaded.get("epoch", 0))
        global_step = int(ckpt_loaded.get("global_step", 0))
        best_loss = float(ckpt_loaded.get("best_loss", float("inf")))
        history = list(ckpt_loaded.get("history", []))
    else:
        flat_for_vocab = [c for sub in all_caps for c in sub]
        tokenizer = SimpleTextTokenizer.build_from_texts(flat_for_vocab, max_vocab=args.max_vocab, max_len=32)
        config = make_vision_config(
            model_size=args.model_size,
            image_size=args.image_size,
            vocab_size=tokenizer.vocab_size,
            class_names=class_names,
        )

    print(f"[LittleDiff-Vision] Pre-tokenizing captions (vocab={tokenizer.vocab_size:,})...", flush=True)
    flat_ids, flat_mask, cap_offsets, cap_counts = pretokenize_all(all_caps, tokenizer)

    model = LittleVisionNet(config).to(device)
    if ckpt_loaded is not None:
        model.load_state_dict(ckpt_loaded["model_state_dict"])

    ema = EMA(model, decay=args.ema_decay)
    if ckpt_loaded is not None and "ema_state_dict" in ckpt_loaded:
        ema.shadow.load_state_dict(ckpt_loaded["ema_state_dict"])

    optimizer_kwargs = {"lr": args.lr, "betas": (0.9, 0.98), "weight_decay": args.weight_decay}
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
    except Exception:
        optimizer_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)

    if ckpt_loaded is not None and "optimizer_state_dict" in ckpt_loaded:
        try:
            optimizer.load_state_dict(ckpt_loaded["optimizer_state_dict"])
        except Exception:
            pass
    ckpt_loaded = None

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_fp16)

    bf16_model: Optional[LittleVisionNet] = None
    master_params: List[torch.nn.Parameter] = []
    bf16_params: List[torch.nn.Parameter] = []
    if use_bf16_pure:
        bf16_model = LittleVisionNet(config).to(device=device, dtype=torch.bfloat16)
        master_params = list(model.parameters())
        bf16_params = list(bf16_model.parameters())
        with torch.no_grad():
            for mp, bp in zip(master_params, bf16_params):
                bp.copy_(mp)

    n_total = all_imgs.shape[0]
    epoch_samples = min(n_total, max(args.batch_size * 4, int(args.epoch_samples)))
    steps_per_epoch = max(1, epoch_samples // args.batch_size)

    if args.max_minutes > 0:
        target_epochs = start_epoch + max(50, args.add_epochs if args.add_epochs > 0 else 500)
    elif args.add_epochs > 0:
        target_epochs = start_epoch + args.add_epochs
    else:
        target_epochs = max(args.epochs, start_epoch + 1)

    total_planned_steps = max(1, (target_epochs - start_epoch) * steps_per_epoch)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 72)
    print("LittleDiff-Vision From-Scratch Image Reader & Describer Training")
    print(f"  Device      : {dev_name} ({'Pure-BF16 + Flash-SDPA' if use_bf16_pure else 'AMP'})")
    print(f"  Corpus      : {n_total:,} slots ({epoch_samples:,}/epoch) | {len(class_names)} classes | vocab={tokenizer.vocab_size:,}")
    print(f"  Model       : LittleVisionNet [{args.model_size}] ({model.count_parameters() / 1e6:.2f}M params)")
    print(f"  Checkpoint  : {save_name}")
    print(f"  Schedule    : Epochs {start_epoch + 1} -> {target_epochs} | Batch {args.batch_size} | LR {args.lr} -> {args.min_lr}")
    print("=" * 72, flush=True)

    train_start = time.time()
    deadline = (train_start + args.max_minutes * 60.0) if args.max_minutes > 0 else None

    def build_log_payload(status: str, ep: int, last_l: Optional[float], ips: float, ep_pct: int = 0) -> dict:
        return {
            "status": status,
            "arch": "vision_describer",
            "checkpoint": save_name,
            "epoch": ep,
            "target_epochs": target_epochs,
            "epoch_pct": ep_pct,
            "global_step": global_step,
            "last_loss": round(last_l, 5) if last_l is not None else None,
            "best_loss": round(best_loss, 5) if best_loss < 1e9 else None,
            "images_per_sec": round(ips, 1),
            "device": dev_name,
            "params": model.count_parameters(),
            "image_size": config.image_size,
            "history": history[-300:],
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    write_training_log(build_log_payload("running", start_epoch, history[-1]["loss"] if history else None, 0.0, 0))

    last_epoch = start_epoch
    run_step_idx = 0
    deck_perm = torch.randperm(n_total)
    deck_pos = 0

    for epoch in range(start_epoch + 1, target_epochs + 1):
        if STOP_REQUESTED:
            break
        if deadline is not None and time.time() >= deadline:
            break

        if bf16_model is not None:
            bf16_model.train()
        else:
            model.train()

        if deck_pos + epoch_samples > n_total:
            deck_perm = torch.randperm(n_total)
            deck_pos = 0
        epoch_indices = deck_perm[deck_pos : deck_pos + epoch_samples]
        deck_pos += epoch_samples

        ep_t0 = time.time()
        last_prog_t = ep_t0
        tot_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        cap_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        cls_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        cls_correct = torch.zeros((), device=device, dtype=torch.float32)
        cls_valid = torch.zeros((), device=device, dtype=torch.float32)
        ep_batches = 0
        ep_imgs = 0

        for step_i in range(steps_per_epoch):
            if STOP_REQUESTED or (deadline is not None and time.time() >= deadline):
                break

            b_idx = epoch_indices[step_i * args.batch_size : (step_i + 1) * args.batch_size]
            if b_idx.numel() < 4:
                continue

            x_u8 = all_imgs[b_idx].to(device, non_blocking=True)
            y_cls = all_cls[b_idx].to(device, non_blocking=True)
            y_style = all_style[b_idx].to(device, non_blocking=True)

            off = cap_offsets[b_idx]
            cnt = cap_counts[b_idx]
            rand_pick = (torch.rand(b_idx.shape[0]) * cnt.float()).long().clamp(min=0)
            chosen = off + rand_pick
            cap_ids = flat_ids[chosen].to(device, dtype=torch.long, non_blocking=True)
            cap_mask = flat_mask[chosen].to(device, non_blocking=True)

            x = x_u8.to(torch.bfloat16 if use_bf16_pure else torch.float32).mul_(1.0 / 127.5).sub_(1.0)
            flip = (torch.rand(x.shape[0], 1, 1, 1, device=device) < 0.5)
            x = torch.where(flip, x.flip(-1), x)
            bright = 1.0 + (torch.rand(x.shape[0], 1, 1, 1, device=device, dtype=x.dtype) - 0.5) * 0.16
            x = (x * bright).clamp_(-1.0, 1.0)

            cur_lr = get_lr(run_step_idx, total_planned_steps, args.lr, args.min_lr, args.warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)

            def compute_losses(out: dict):
                targets = cap_ids[:, 1:].contiguous()
                lm_logits = out["lm_logits"].float()
                cap_loss = F.cross_entropy(
                    lm_logits.reshape(-1, lm_logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=tokenizer.pad_id,
                    label_smoothing=0.05,
                )
                valid_mask = y_cls >= 0
                if valid_mask.any():
                    c_logits = out["class_logits"][valid_mask].float()
                    c_targets = y_cls[valid_mask]
                    cls_loss = F.cross_entropy(c_logits, c_targets, label_smoothing=0.05)
                    with torch.no_grad():
                        cls_correct.add_((c_logits.argmax(dim=-1) == c_targets).float().sum())
                        cls_valid.add_(valid_mask.float().sum())
                else:
                    cls_loss = torch.zeros((), device=device, dtype=torch.float32)

                style_loss = F.cross_entropy(out["style_logits"].float(), y_style)

                scale = (bf16_model if bf16_model is not None else model).clip_logit_scale.exp().clamp(1.0, 40.0).float()
                logits_clip = scale * (out["img_clip"] @ out["txt_clip"].t())
                clip_targets = torch.arange(logits_clip.shape[0], device=device)
                clip_loss = 0.5 * (F.cross_entropy(logits_clip, clip_targets) + F.cross_entropy(logits_clip.t(), clip_targets))

                total = cap_loss + 0.65 * cls_loss + 0.20 * style_loss + 0.18 * clip_loss
                return total, cap_loss.detach(), cls_loss.detach()

            if bf16_model is not None:
                out = bf16_model(x, cap_ids, cap_mask)
                total_loss, cap_l, cls_l = compute_losses(out)
                total_loss.backward()
                for mp, bp in zip(master_params, bf16_params):
                    if bp.grad is not None:
                        mp.grad = bp.grad.float()
                        bp.grad = None
                torch.nn.utils.clip_grad_norm_(master_params, 1.0)
                optimizer.step()
                with torch.no_grad():
                    for mp, bp in zip(master_params, bf16_params):
                        bp.copy_(mp)
                ema.update(model, global_step)
            else:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp_fp16):
                    out = model(x, cap_ids, cap_mask)
                    total_loss, cap_l, cls_l = compute_losses(out)
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                ema.update(model, global_step)

            tot_loss_acc.add_(total_loss.detach())
            cap_loss_acc.add_(cap_l)
            cls_loss_acc.add_(cls_l)
            ep_batches += 1
            ep_imgs += x.shape[0]
            global_step += 1
            run_step_idx += 1

            now_t = time.time()
            if (now_t - last_prog_t) >= 18.0:
                el = max(1e-3, now_t - ep_t0)
                ips_now = ep_imgs / el
                pct = int(100 * (step_i + 1) / steps_per_epoch)
                rem_s = max(0.0, (steps_per_epoch - (step_i + 1)) * (el / max(1, step_i + 1)))
                avg_tot = float((tot_loss_acc / max(1, ep_batches)).item())
                avg_cap = float((cap_loss_acc / max(1, ep_batches)).item())
                acc_pct = 100.0 * float((cls_correct / cls_valid.clamp(min=1.0)).item())
                print(
                    f"  [Vision Ep {epoch:03d} | {step_i + 1:3d}/{steps_per_epoch} ({pct:2d}%) | "
                    f"loss {avg_tot:.3f} | cap {avg_cap:.3f} | cls_acc {acc_pct:4.1f}% | {ips_now:5.0f} img/s | ~{rem_s/60.0:.1f}m left]",
                    flush=True,
                )
                write_training_log(build_log_payload("running", epoch - 1, avg_tot, ips_now, pct))
                last_prog_t = now_t

        if ep_batches == 0:
            break

        ep_sec = max(1e-3, time.time() - ep_t0)
        avg_loss = float((tot_loss_acc / ep_batches).item())
        avg_cap = float((cap_loss_acc / ep_batches).item())
        avg_cls = float((cls_loss_acc / ep_batches).item())
        acc_pct = 100.0 * float((cls_correct / cls_valid.clamp(min=1.0)).item())
        ips = ep_imgs / ep_sec
        best_loss = min(best_loss, avg_loss)
        last_epoch = epoch

        history.append(
            {
                "epoch": epoch,
                "step": global_step,
                "loss": round(avg_loss, 5),
                "cap_loss": round(avg_cap, 5),
                "cls_acc": round(acc_pct, 2),
                "lr": round(cur_lr, 7),
                "sec": round(ep_sec, 1),
            }
        )

        ckpt_payload = {
            "arch": "vision_describer",
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "config": config.to_dict(),
            "tokenizer": tokenizer.to_dict(),
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history[-500:],
        }
        save_checkpoint_atomic(ckpt_payload, primary_ckpt_path)

        eta_min = ((target_epochs - epoch) * ep_sec) / 60.0
        print(
            f"Vision Epoch {epoch:03d}/{target_epochs:03d} | loss {avg_loss:.4f} | cap {avg_cap:.4f} | "
            f"cls_acc {acc_pct:5.1f}% | {ips:5.0f} img/s | {ep_sec:5.1f}s | ETA {eta_min:.1f}m | saved {save_name}",
            flush=True,
        )
        write_training_log(build_log_payload("running", epoch, avg_loss, ips, 100))

    final_status = "stopped" if STOP_REQUESTED else "finished"
    write_training_log(build_log_payload(final_status, last_epoch, history[-1]["loss"] if history else None, 0.0, 100))
    print(f"[LittleDiff-Vision] Finished in {(time.time() - train_start) / 60.0:.1f} minutes.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LittleDiff-Vision from-scratch Image Reader & Describer.")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--image_size", type=int, default=64)
    p.add_argument("--model_size", type=str, default="medium", choices=["base", "medium", "large"])
    p.add_argument("--save_name", type=str, default="vision_describer_64px.pt")
    p.add_argument("--flickr_shards", type=int, default=4)
    p.add_argument("--flickr_boost", type=int, default=4)
    p.add_argument("--max_vocab", type=int, default=6144)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--add_epochs", type=int, default=0)
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--epoch_samples", type=int, default=60000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--min_lr", type=float, default=2e-5)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--weight_decay", type=float, default=0.02)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--resume", type=str, default="latest")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_vision(parse_args())
