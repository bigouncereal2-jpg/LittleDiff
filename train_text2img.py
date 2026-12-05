import argparse
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path
from typing import List, Optional

import torch

from dataset import make_image_grid
from model import EMA
from text_dataset import load_text2img_corpus
from text_model import (
    SimpleTextTokenizer,
    TextFlowUNet,
    TextModelConfig,
    TextRectifiedFlow,
)

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
SAMPLES_DIR = ROOT_DIR / "outputs" / "samples"
LOG_PATH = ROOT_DIR / "outputs" / "training_log.json"

T2I_SIZE_PRESETS = {
    "base":   dict(base_channels=64,  channel_mults=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8), num_heads=4, text_dim=256, text_layers=4, text_heads=4),
    "medium": dict(base_channels=96,  channel_mults=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8), num_heads=4, text_dim=256, text_layers=4, text_heads=4),
    "large":  dict(base_channels=128, channel_mults=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8), num_heads=4, text_dim=384, text_layers=4, text_heads=6),
}

VALIDATION_PROMPTS = [
    "a photo of a cute border terrier dog on green grass",
    "a photo of a cute tri-color calico cat sitting",
    "a photo of a red car on a road",
    "a blue airplane flying under a blue sky",
    "a black and white hand-drawn sketch of the eiffel tower",
    "a ship sailing on the blue ocean",
    "a woman in a red shirt standing outdoors",
    "a colorful photo of blooming flowers in a garden",
]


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
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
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


def generate_t2i_validation_grid(
    model: TextFlowUNet,
    tokenizer: SimpleTextTokenizer,
    flow: TextRectifiedFlow,
    device: torch.device,
    epoch: int,
    prefix: str = "t2i",
    steps: int = 32,
    cfg_scale: float = 4.5,
) -> Path:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    prompts = VALIDATION_PROMPTS * 2
    samples, _ = flow.sample(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        device=device,
        negative_prompt="",
        steps=steps,
        cfg_scale=cfg_scale,
        solver="heun",
        seed=42,
    )
    scale = 4 if model.config.image_size <= 32 else 2
    grid = make_image_grid(samples, nrow=8, padding=3, pad_value=18, scale=scale, resample="nearest")
    epoch_path = SAMPLES_DIR / f"{prefix}_epoch_{epoch:04d}.png"
    latest_path = SAMPLES_DIR / "latest.png"
    grid.save(epoch_path)
    shutil.copyfile(epoch_path, latest_path)
    return epoch_path


def train_t2i(args: argparse.Namespace) -> None:
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        device = torch.device("cpu")
        gpu_name = "CPU"
        use_bf16 = False
        amp_dtype = torch.float32

    use_amp = device.type == "cuda"
    use_pure_bf16 = (device.type == "cuda") and use_bf16
    use_grad_scaler = use_amp and (not use_pure_bf16) and (amp_dtype == torch.float16)

    save_name = Path(args.save_name).name if args.save_name else f"text2img_{args.model_size}_{args.image_size}px.pt"
    if not save_name.endswith(".pt"):
        save_name += ".pt"
    primary_ckpt_path = CHECKPOINT_DIR / save_name

    resume_path: Optional[Path] = None
    if args.resume and args.resume.lower() not in ("none", "false", "fresh"):
        if args.resume.lower() == "latest":
            if primary_ckpt_path.exists():
                resume_path = primary_ckpt_path
        else:
            cand = Path(args.resume)
            if not cand.exists():
                cand = CHECKPOINT_DIR / args.resume
            if cand.exists():
                resume_path = cand

    images_u8, captions_list = load_text2img_corpus(
        data_dir=args.data_dir,
        image_size=args.image_size,
        flickr_shards=args.flickr_shards,
        flickr_boost=args.flickr_boost,
        include_megamix=not args.flickr_only,
    )
    dataset_size = images_u8.shape[0]

    ckpt = None
    if resume_path is not None:
        print(f"[LittleDiff-T2I] Resuming from {resume_path}", flush=True)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = TextModelConfig.from_dict(ckpt["config"])
        tokenizer = SimpleTextTokenizer.from_dict(ckpt["tokenizer"])
        args.image_size = config.image_size
    else:
        flat_caps = [c for group in captions_list for c in group]
        tokenizer = SimpleTextTokenizer.build_from_texts(flat_caps, max_vocab=args.max_vocab, min_freq=2, max_len=32)
        preset = T2I_SIZE_PRESETS.get(args.model_size.lower(), T2I_SIZE_PRESETS["medium"])
        attn_res = preset["attn_resolutions"]
        if args.image_size <= 16:
            attn_res = (8, 4)
        elif args.image_size >= 96:
            attn_res = (12,)
        config = TextModelConfig(
            arch="text_flow_unet",
            image_size=args.image_size,
            in_channels=3,
            base_channels=preset["base_channels"],
            channel_mults=preset["channel_mults"],
            num_res_blocks=preset["num_res_blocks"],
            attn_resolutions=attn_res,
            num_heads=preset["num_heads"],
            dropout=0.1,
            vocab_size=tokenizer.vocab_size,
            max_text_len=tokenizer.max_len,
            text_dim=preset["text_dim"],
            text_layers=preset["text_layers"],
            text_heads=preset["text_heads"],
        )

    print(f"[LittleDiff-T2I] Pre-tokenizing captions (vocab={tokenizer.vocab_size:,}, max_len={tokenizer.max_len})...", flush=True)
    max_variants = 5
    tok_variants = torch.full((dataset_size, max_variants, tokenizer.max_len), tokenizer.pad_id, dtype=torch.int16)
    num_variants = torch.ones((dataset_size,), dtype=torch.int8)
    for i, group in enumerate(captions_list):
        k = min(max_variants, len(group))
        num_variants[i] = k
        for v_idx in range(k):
            tok_variants[i, v_idx] = torch.tensor(tokenizer.encode(group[v_idx]), dtype=torch.int16)

    null_ids, null_mask = tokenizer.encode_batch([""], device=device)

    model = TextFlowUNet(config).to(device)
    ema = EMA(model, decay=args.ema_decay)
    flow = TextRectifiedFlow(cfg_drop_prob=args.cfg_drop, logit_normal_std=1.0, clip_weight=args.clip_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")
    history: List[dict] = []

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            ema.load_state_dict(ckpt["ema_state_dict"])
        else:
            ema = EMA(model, decay=args.ema_decay)
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        history = list(ckpt.get("history", []))

    if use_pure_bf16:
        compute_model = TextFlowUNet(config).to(device=device, dtype=torch.bfloat16)
        master_params = list(model.parameters())
        compute_params = list(compute_model.parameters())
        with torch.no_grad():
            torch._foreach_copy_(compute_params, master_params)
    else:
        compute_model = model
        master_params = list(model.parameters())
        compute_params = master_params

    epoch_samples = dataset_size
    if args.epoch_samples > 0 and dataset_size > args.epoch_samples:
        epoch_samples = args.epoch_samples

    if args.max_minutes > 0:
        est_epoch_sec = history[-1]["sec"] if history else 150.0
        est_epochs = max(1, int((args.max_minutes * 60.0) / max(15.0, est_epoch_sec)) + 4)
        target_epochs = start_epoch + est_epochs
    elif args.add_epochs > 0:
        target_epochs = start_epoch + args.add_epochs
    else:
        target_epochs = args.epochs

    if start_epoch >= target_epochs:
        print(f"[LittleDiff-T2I] Already at epoch {start_epoch} >= {target_epochs}. Use --add_epochs or --max_minutes.")
        return

    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, (epoch_samples // args.batch_size) // grad_accum)
    run_start_step = global_step
    run_total_steps = max(1, (target_epochs - start_epoch) * steps_per_epoch)
    total_steps = max(1, target_epochs * steps_per_epoch)
    deadline = (time.time() + args.max_minutes * 60.0) if args.max_minutes > 0 else None

    param_count = model.count_parameters()
    precision_tag = "Pure-BF16 + FP32-Master + Flash-SDPA" if use_pure_bf16 else f"AMP={use_amp}"
    print("=" * 72)
    print("LittleDiff-T2I From-Scratch Free-Text Image AI Training")
    print(f"  Device      : {gpu_name} ({precision_tag})")
    print(f"  Corpus      : {dataset_size:,} slots ({epoch_samples:,}/epoch rotating deck) | vocab={tokenizer.vocab_size:,}")
    print(f"  Model       : TextFlowUNet [{args.model_size}] ({param_count / 1e6:.2f}M params, text_dim={config.text_dim}, layers={config.text_layers})")
    print(f"  Checkpoint  : {primary_ckpt_path.name}")
    budget_str = f" | Time budget {args.max_minutes:.0f}m" if args.max_minutes > 0 else ""
    print(f"  Schedule    : Epochs {start_epoch + 1} -> {target_epochs}{budget_str} | Batch {args.batch_size}x{grad_accum} | LR {args.lr:g} -> {args.min_lr:g}")
    print("=" * 72, flush=True)

    train_start_time = time.time()

    def build_log_payload(status: str, current_epoch: int, last_loss: Optional[float], last_sps: float, epoch_pct: int = 0) -> dict:
        return {
            "status": status,
            "device": gpu_name,
            "dataset": "text2img (Flickr30k + Captioned MegaMix)",
            "dataset_size": dataset_size,
            "epoch_samples": epoch_samples,
            "image_size": config.image_size,
            "params": param_count,
            "epoch": current_epoch,
            "epoch_pct": epoch_pct,
            "target_epochs": target_epochs,
            "global_step": global_step,
            "best_loss": best_loss if math.isfinite(best_loss) else None,
            "last_loss": last_loss,
            "images_per_sec": round(last_sps, 1),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": config.to_dict(),
            "history": history[-500:],
        }

    write_training_log(build_log_payload("running", start_epoch, history[-1]["loss"] if history else None, 0.0))

    stop_requested = False

    def _handle_stop(signum, frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_stop)

    use_run_schedule = (start_epoch > 0) and (args.add_epochs > 0 or args.max_minutes > 0)
    run_warmup = min(args.warmup_steps, 200) if use_run_schedule else args.warmup_steps

    def current_step_lr() -> float:
        if use_run_schedule:
            return get_lr(global_step - run_start_step, run_total_steps, args.lr, args.min_lr, run_warmup)
        return get_lr(global_step, total_steps, args.lr, args.min_lr, args.warmup_steps)

    deck_perm = torch.randperm(dataset_size)
    deck_pos = 0

    def draw_epoch_indices(count: int) -> torch.Tensor:
        nonlocal deck_perm, deck_pos
        chunks = []
        need = count
        while need > 0:
            rem = dataset_size - deck_pos
            if rem <= 0:
                deck_perm = torch.randperm(dataset_size)
                deck_pos = 0
                rem = dataset_size
            take = min(need, rem)
            chunks.append(deck_perm[deck_pos : deck_pos + take])
            deck_pos += take
            need -= take
        return torch.cat(chunks, dim=0)

    sample_prefix = Path(save_name).stem

    try:
        completed_epoch = start_epoch
        for epoch in range(start_epoch + 1, target_epochs + 1):
            compute_model.train()
            epoch_start = time.time()
            last_report_t = epoch_start
            running_flow_t = torch.zeros((), device=device, dtype=torch.float32)
            running_clip_t = torch.zeros((), device=device, dtype=torch.float32)
            num_batches = 0

            compute_model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

            def do_step_update() -> None:
                nonlocal global_step
                lr = current_step_lr()
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                if use_pure_bf16:
                    for mp, bp in zip(master_params, compute_params):
                        if bp.grad is not None:
                            mp.grad = bp.grad.float()
                    torch.nn.utils.clip_grad_norm_(master_params, args.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    compute_model.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        torch._foreach_copy_(compute_params, master_params)
                elif use_grad_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(master_params, args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    torch.nn.utils.clip_grad_norm_(master_params, args.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                global_step += 1
                ema.update(model, global_step)

            usable = (epoch_samples // args.batch_size) * args.batch_size
            perm = draw_epoch_indices(usable).view(-1, args.batch_size)
            total_b = perm.shape[0]

            for batch_idx in range(total_b):
                if stop_requested:
                    raise KeyboardInterrupt()
                idx = perm[batch_idx]
                x = images_u8[idx].to(device, non_blocking=True)
                if use_pure_bf16:
                    x = x.to(torch.bfloat16).mul_(1.0 / 127.5).sub_(1.0)
                else:
                    x = x.float().mul_(1.0 / 127.5).sub_(1.0)
                flip_mask = torch.rand((x.shape[0], 1, 1, 1), device=device) < 0.5
                x = torch.where(flip_mask, x.flip(-1), x)

                nv = num_variants[idx].long()
                v_pick = (torch.rand(idx.shape[0]) * nv.float()).long().clamp(max=max_variants - 1)
                tok_ids = tok_variants[idx, v_pick].to(device=device, dtype=torch.long, non_blocking=True)
                tok_mask = tok_ids != tokenizer.pad_id

                if use_pure_bf16:
                    total_loss, fl_loss, cl_loss = flow.training_loss(compute_model, x, tok_ids, tok_mask, null_ids, null_mask)
                    (total_loss / grad_accum).backward()
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        total_loss, fl_loss, cl_loss = flow.training_loss(compute_model, x, tok_ids, tok_mask, null_ids, null_mask)
                        scaled_loss = total_loss / grad_accum
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                running_flow_t.add_(fl_loss)
                running_clip_t.add_(cl_loss)
                num_batches += 1
                accum_count += 1
                if accum_count >= grad_accum or (batch_idx == total_b - 1):
                    do_step_update()
                    accum_count = 0

                now = time.time()
                if (now - last_report_t) >= 20.0:
                    last_report_t = now
                    el = max(1e-6, now - epoch_start)
                    done_b = batch_idx + 1
                    pct = int(round(100.0 * done_b / max(1, total_b)))
                    sps = (done_b * args.batch_size) / el
                    rem_s = ((total_b - done_b) * args.batch_size) / max(1.0, sps)
                    cur_fl = float(running_flow_t.item()) / max(1, num_batches)
                    cur_cl = float(running_clip_t.item()) / max(1, num_batches)
                    print(
                        f"  [T2I Ep {epoch:03d} | {done_b}/{total_b} ({pct:2d}%) | "
                        f"flow {cur_fl:.4f} | clip {cur_cl:.3f} | {sps:5.0f} img/s | ~{rem_s / 60:.1f}m left]",
                        flush=True,
                    )
                    write_training_log(build_log_payload("running", epoch - 1, round(cur_fl, 5), sps, epoch_pct=pct))

            completed_epoch = epoch
            epoch_time = max(1e-6, time.time() - epoch_start)
            avg_flow = float(running_flow_t.item()) / max(1, num_batches)
            avg_clip = float(running_clip_t.item()) / max(1, num_batches)
            imgs_per_sec = (num_batches * args.batch_size) / epoch_time
            current_lr = optimizer.param_groups[0]["lr"]

            if avg_flow < best_loss:
                best_loss = avg_flow

            history.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(avg_flow, 5),
                    "clip_loss": round(avg_clip, 4),
                    "lr": round(current_lr, 7),
                    "sec": round(epoch_time, 2),
                    "imgs_per_sec": round(imgs_per_sec, 1),
                }
            )

            hit_deadline = (deadline is not None) and (time.time() >= deadline)
            is_final = (epoch == target_epochs) or hit_deadline

            sample_note = ""
            if epoch in (1, 2) or (epoch % args.sample_every == 0) or is_final:
                sample_path = generate_t2i_validation_grid(
                    model=ema.shadow,
                    tokenizer=tokenizer,
                    flow=flow,
                    device=device,
                    epoch=epoch,
                    prefix=sample_prefix,
                    steps=args.sample_steps,
                    cfg_scale=args.sample_cfg,
                )
                sample_note = f" | saved {sample_path.name}"

            ckpt_payload = {
                "arch": "text_flow_unet",
                "config": config.to_dict(),
                "tokenizer": tokenizer.to_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_loss": best_loss,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history[-500:],
            }
            save_checkpoint_atomic(ckpt_payload, primary_ckpt_path)
            write_training_log(build_log_payload("running", epoch, avg_flow, imgs_per_sec, epoch_pct=100))

            if deadline is not None:
                eta_label = f"Left {max(0.0, deadline - time.time()) / 60:.1f}m"
            else:
                eta_label = f"ETA {((target_epochs - epoch) * epoch_time) / 60:.1f}m"

            print(
                f"T2I Epoch {epoch:03d}/{target_epochs:03d} | flow {avg_flow:.4f} | clip {avg_clip:.3f} | "
                f"lr {current_lr:.2e} | {imgs_per_sec:5.0f} img/s | {epoch_time:4.1f}s | {eta_label}{sample_note}",
                flush=True,
            )

            if hit_deadline:
                print(f"[LittleDiff-T2I] Reached {args.max_minutes:.0f}-minute training budget cleanly at epoch {epoch}.", flush=True)
                break

        write_training_log(
            build_log_payload(
                "completed",
                completed_epoch,
                history[-1]["loss"] if history else None,
                history[-1]["imgs_per_sec"] if history else 0.0,
            )
        )
        print(f"[LittleDiff-T2I] Finished in {(time.time() - train_start_time) / 60:.1f} minutes.")
    except KeyboardInterrupt:
        print("\n[LittleDiff-T2I] Stop requested. Saving checkpoint safely...")
        last_epoch = history[-1]["epoch"] if history else start_epoch
        ckpt_payload = {
            "arch": "text_flow_unet",
            "config": config.to_dict(),
            "tokenizer": tokenizer.to_dict(),
            "epoch": last_epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history[-500:],
        }
        save_checkpoint_atomic(ckpt_payload, primary_ckpt_path)
        write_training_log(build_log_payload("stopped", last_epoch, history[-1]["loss"] if history else None, 0.0))
        print(f"[LittleDiff-T2I] Saved {primary_ckpt_path.name} safely.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LittleDiff-T2I from-scratch Free-Text Image AI.")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--image_size", type=int, default=32)
    p.add_argument("--model_size", type=str, default="medium", choices=["base", "medium", "large"])
    p.add_argument("--save_name", type=str, default="")
    p.add_argument("--flickr_shards", type=int, default=4, help="Flickr30k parquet shards (1..9, ~3.5k photos each)")
    p.add_argument("--flickr_boost", type=int, default=3, help="Upweight factor for human-captioned Flickr30k photos")
    p.add_argument("--flickr_only", action="store_true")
    p.add_argument("--max_vocab", type=int, default=6144)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--add_epochs", type=int, default=0)
    p.add_argument("--max_minutes", type=float, default=0.0)
    p.add_argument("--epoch_samples", type=int, default=50000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=1.5e-5)
    p.add_argument("--warmup_steps", type=int, default=400)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9995)
    p.add_argument("--cfg_drop", type=float, default=0.14)
    p.add_argument("--clip_weight", type=float, default=0.06)
    p.add_argument("--sample_every", type=int, default=2)
    p.add_argument("--sample_steps", type=int, default=32)
    p.add_argument("--sample_cfg", type=float, default=4.5)
    p.add_argument("--resume", type=str, default="latest")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_t2i(parse_args())
