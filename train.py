import argparse
import json
import math
import os
import shutil
import signal
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from dataset import (
    CIFAR10_CLASSES,
    load_fast_dataset_tensors,
    load_training_dataset,
    make_image_grid,
)
from model import EMA, FlowUNet, ModelConfig, RectifiedFlow

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
SAMPLES_DIR = ROOT_DIR / "outputs" / "samples"
LOG_PATH = ROOT_DIR / "outputs" / "training_log.json"


MODEL_SIZE_PRESETS = {
    "base":   dict(base_channels=64,  channel_mults=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(8,),     num_heads=4),
    "medium": dict(base_channels=96,  channel_mults=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8),  num_heads=4),
    "large":  dict(base_channels=128, channel_mults=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16, 8),  num_heads=4),
    "xl":     dict(base_channels=128, channel_mults=(1, 2, 3, 3), num_res_blocks=2, attn_resolutions=(16, 8),  num_heads=8),
    "ultra":  dict(base_channels=128, channel_mults=(1, 2, 3, 4), num_res_blocks=3, attn_resolutions=(16, 8),  num_heads=8),
}


def build_default_config(
    image_size: int,
    num_classes: int,
    class_names: List[str],
    base_channels: int,
    model_size: str = "base",
) -> ModelConfig:
    size_key = model_size.lower()
    preset = MODEL_SIZE_PRESETS.get(size_key, MODEL_SIZE_PRESETS["base"])
    eff_base_ch = base_channels if (size_key == "base" and base_channels > 0) else preset["base_channels"]
    mults = preset["channel_mults"]
    num_res_blocks = preset["num_res_blocks"]
    num_heads = preset["num_heads"]
    attn_res = preset["attn_resolutions"]

    if image_size <= 16:
        mults = mults[:3]
        attn_res = (8, 4)
    elif image_size <= 32:
        pass
    elif image_size <= 64:
        if len(mults) < 4:
            mults = (1, 2, 2, 4)
        attn_res = (16, 8)
    elif image_size <= 96:
        attn_res = (12,)
    else:
        mults = (1, 1, 2, 2, 4)
        attn_res = (16, 8)

    return ModelConfig(
        image_size=image_size,
        in_channels=3,
        base_channels=eff_base_ch,
        channel_mults=mults,
        num_res_blocks=num_res_blocks,
        attn_resolutions=attn_res,
        num_heads=num_heads,
        dropout=0.1,
        num_classes=num_classes,
        class_names=tuple(class_names),
    )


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


def generate_validation_grid(
    model: FlowUNet,
    flow: RectifiedFlow,
    device: torch.device,
    epoch: int,
    steps: int = 32,
    cfg_scale: float = 3.0,
    prefix: str = "",
) -> Path:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    num_classes = model.config.num_classes
    if num_classes > 0:
        cols = min(num_classes, 10)
        rows = 4
        class_ids = []
        for _ in range(rows):
            for c in range(cols):
                class_ids.append(c)
        n_samples = len(class_ids)
        nrow = cols
    else:
        class_ids = None
        n_samples = 16
        nrow = 4

    samples, _ = flow.sample(
        model=model,
        num_samples=n_samples,
        device=device,
        class_ids=class_ids,
        steps=steps,
        cfg_scale=cfg_scale if num_classes > 0 else 1.0,
        solver="heun",
        seed=42,
    )
    scale = 6 if model.config.image_size <= 16 else (3 if model.config.image_size <= 32 else (2 if model.config.image_size <= 64 else 1))
    grid = make_image_grid(samples, nrow=nrow, padding=3, pad_value=18, scale=scale, resample="nearest")

    stem = f"{prefix}_epoch_{epoch:04d}.png" if prefix else f"epoch_{epoch:04d}.png"
    epoch_path = SAMPLES_DIR / stem
    latest_path = SAMPLES_DIR / "latest.png"
    grid.save(epoch_path)
    shutil.copyfile(epoch_path, latest_path)
    return epoch_path


def prepare_cifar10_ram_tensors(data_dir: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    return load_cifar10_fast_tensors(data_dir=data_dir)


def train(args: argparse.Namespace) -> None:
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
    use_grad_scaler = use_amp and (amp_dtype == torch.float16)

    if args.save_name:
        save_name = Path(args.save_name).name
    elif args.dataset.lower() != "cifar10" or args.model_size != "base" or args.image_size != 32:
        save_name = f"{args.dataset.lower()}_{args.model_size}_{args.image_size}px.pt"
    else:
        save_name = "latest.pt"
    if not save_name.endswith(".pt"):
        save_name += ".pt"
    primary_ckpt_path = CHECKPOINT_DIR / save_name

    resume_path: Optional[Path] = None
    if args.resume and args.resume.lower() not in ("none", "false", "fresh"):
        if args.resume.lower() == "latest":
            if primary_ckpt_path.exists():
                resume_path = primary_ckpt_path
            elif save_name == "latest.pt" and (CHECKPOINT_DIR / "latest.pt").exists():
                resume_path = CHECKPOINT_DIR / "latest.pt"
        else:
            candidate = Path(args.resume)
            if not candidate.exists():
                candidate = CHECKPOINT_DIR / args.resume
            if candidate.exists():
                resume_path = candidate

    ckpt = None
    if resume_path is not None:
        print(f"[LittleDiff] Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = ModelConfig.from_dict(ckpt["config"])
        args.image_size = config.image_size
    else:
        config = None

    ds_lower = args.dataset.lower()
    use_fast_cifar = ds_lower in (
        "cifar10",
        "cifar100",
        "stl10",
        "tiny_imagenet",
        "pets_special",
        "drawings",
        "anime",
        "paintings",
        "mega_mix",
    )
    if use_fast_cifar:
        cifar_images, cifar_labels, class_names = load_fast_dataset_tensors(
            dataset_name=ds_lower,
            data_dir=args.data_dir,
            image_size=args.image_size,
        )
        dataset_size = len(cifar_labels)
        loader = None
    else:
        ds, class_names = load_training_dataset(
            dataset_name=args.dataset,
            data_dir=args.data_dir,
            image_size=args.image_size,
        )
        dataset_size = len(ds)
        cifar_images = None
        cifar_labels = None
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=len(ds) >= args.batch_size,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    if config is None:
        config = build_default_config(
            image_size=args.image_size,
            num_classes=len(class_names),
            class_names=class_names,
            base_channels=args.base_channels,
            model_size=args.model_size,
        )

    use_pure_bf16 = (device.type == "cuda") and use_bf16

    model = FlowUNet(config).to(device)
    ema = EMA(model, decay=args.ema_decay)
    flow = RectifiedFlow(cfg_drop_prob=args.cfg_drop, logit_normal_std=1.0)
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
                print("[LittleDiff] Optimizer state format changed; continuing cleanly with fresh fused AdamW moments.")
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        history = list(ckpt.get("history", []))

    if use_pure_bf16:
        compute_model = FlowUNet(config).to(device=device, dtype=torch.bfloat16)
        master_params = list(model.parameters())
        compute_params = list(compute_model.parameters())
        with torch.no_grad():
            torch._foreach_copy_(compute_params, master_params)
    else:
        compute_model = model
        master_params = list(model.parameters())
        compute_params = master_params

    if args.max_minutes > 0:
        est_epoch_sec = history[-1]["sec"] if history else 75.0
        est_epochs = max(1, int((args.max_minutes * 60.0) / max(15.0, est_epoch_sec)) + 4)
        target_epochs = start_epoch + est_epochs
    elif args.add_epochs > 0:
        target_epochs = start_epoch + args.add_epochs
    else:
        target_epochs = args.epochs

    if start_epoch >= target_epochs:
        print(f"[LittleDiff] Checkpoint already at epoch {start_epoch} >= target {target_epochs}. Use --add_epochs or --max_minutes to train further.")
        return

    epoch_samples = dataset_size
    if use_fast_cifar and args.epoch_samples > 0 and dataset_size > args.epoch_samples:
        epoch_samples = args.epoch_samples

    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, (epoch_samples // args.batch_size) // grad_accum) if use_fast_cifar else max(1, len(loader) // grad_accum)
    run_start_step = global_step
    run_total_steps = max(1, (target_epochs - start_epoch) * steps_per_epoch)
    total_steps = max(1, target_epochs * steps_per_epoch)
    deadline = (time.time() + args.max_minutes * 60.0) if args.max_minutes > 0 else None

    param_count = model.count_parameters()
    precision_tag = "Pure-BF16 + FP32-Master + Flash-SDPA" if use_pure_bf16 else f"AMP={use_amp}, dtype={str(amp_dtype).split('.')[-1]}"
    print("=" * 68)
    print(f"LittleDiff From-Scratch Rectified Flow Training")
    print(f"  Device      : {gpu_name} ({precision_tag})")
    ep_cap_note = f", {epoch_samples:,}/epoch rotating deck" if epoch_samples < dataset_size else ""
    print(f"  Dataset     : {args.dataset} ({dataset_size:,} images{ep_cap_note}, {config.image_size}x{config.image_size}, classes={config.num_classes})")
    print(f"  Model       : FlowUNet [{args.model_size}] ({param_count / 1e6:.2f}M params, base_ch={config.base_channels}, mults={config.channel_mults}, res={config.num_res_blocks}, attn={config.attn_resolutions})")
    print(f"  Checkpoint  : {primary_ckpt_path.name}")
    budget_str = f" | Time budget {args.max_minutes:.0f}m" if args.max_minutes > 0 else ""
    eff_bs_str = f"{args.batch_size}x{grad_accum}={args.batch_size * grad_accum}" if grad_accum > 1 else f"{args.batch_size}"
    print(f"  Schedule    : Epochs {start_epoch + 1} -> {target_epochs}{budget_str} | Batch {eff_bs_str} | LR {args.lr:g} -> {args.min_lr:g}")
    print("=" * 68, flush=True)

    train_start_time = time.time()

    def build_log_payload(
        status: str,
        current_epoch: int,
        last_loss: Optional[float],
        last_sps: float,
        epoch_pct: int = 0,
    ) -> dict:
        return {
            "status": status,
            "device": gpu_name,
            "dataset": args.dataset,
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

    deck_perm = torch.randperm(dataset_size) if use_fast_cifar else None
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

    try:
        completed_epoch = start_epoch
        for epoch in range(start_epoch + 1, target_epochs + 1):
            compute_model.train()
            epoch_start = time.time()
            last_report_t = epoch_start
            running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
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

            def maybe_report_progress(batch_idx: int, total_batches: int) -> None:
                nonlocal last_report_t
                now = time.time()
                if (now - last_report_t) < 20.0:
                    return
                last_report_t = now
                elapsed_ep = max(1e-6, now - epoch_start)
                done_b = batch_idx + 1
                pct = int(round(100.0 * done_b / max(1, total_batches)))
                sps = (done_b * args.batch_size) / elapsed_ep
                rem_s = ((total_batches - done_b) * args.batch_size) / max(1.0, sps)
                cur_loss = float(running_loss_t.item()) / max(1, num_batches)
                print(
                    f"  [Ep {epoch:03d} | {done_b}/{total_batches} ({pct:2d}%) | "
                    f"loss {cur_loss:.4f} | {sps:5.0f} img/s | ~{rem_s / 60:.1f}m left]",
                    flush=True,
                )
                write_training_log(build_log_payload("running", epoch - 1, round(cur_loss, 5), sps, epoch_pct=pct))

            if use_fast_cifar:
                usable = (epoch_samples // args.batch_size) * args.batch_size
                perm = draw_epoch_indices(usable).view(-1, args.batch_size)
                total_b = perm.shape[0]

                for batch_idx in range(total_b):
                    if stop_requested:
                        raise KeyboardInterrupt()
                    idx = perm[batch_idx]
                    x = cifar_images[idx].to(device, non_blocking=True)
                    if use_pure_bf16:
                        x = x.to(torch.bfloat16).mul_(1.0 / 127.5).sub_(1.0)
                    else:
                        x = x.float().mul_(1.0 / 127.5).sub_(1.0)
                    flip_mask = torch.rand((x.shape[0], 1, 1, 1), device=device) < 0.5
                    x = torch.where(flip_mask, x.flip(-1), x)
                    y = cifar_labels[idx].to(device, non_blocking=True)

                    if use_pure_bf16:
                        loss = flow.training_loss(compute_model, x, y=y if config.num_classes > 0 else None)
                        (loss / grad_accum).backward()
                    else:
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            loss = flow.training_loss(compute_model, x, y=y if config.num_classes > 0 else None)
                            scaled_loss = loss / grad_accum
                        if use_grad_scaler:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                    running_loss_t.add_(loss.detach().float())
                    num_batches += 1
                    accum_count += 1
                    if accum_count >= grad_accum or (batch_idx == total_b - 1):
                        do_step_update()
                        accum_count = 0
                    maybe_report_progress(batch_idx, total_b)
            else:
                total_b = len(loader)
                for batch_idx, (x, y) in enumerate(loader):
                    if stop_requested:
                        raise KeyboardInterrupt()
                    x = x.to(device, non_blocking=True)
                    if use_pure_bf16:
                        x = x.to(torch.bfloat16)
                    y = y.to(device, non_blocking=True) if config.num_classes > 0 else None

                    if use_pure_bf16:
                        loss = flow.training_loss(compute_model, x, y=y)
                        (loss / grad_accum).backward()
                    else:
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            loss = flow.training_loss(compute_model, x, y=y)
                            scaled_loss = loss / grad_accum
                        if use_grad_scaler:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                    running_loss_t.add_(loss.detach().float())
                    num_batches += 1
                    accum_count += 1
                    if accum_count >= grad_accum or (batch_idx == total_b - 1):
                        do_step_update()
                        accum_count = 0
                    maybe_report_progress(batch_idx, total_b)

            completed_epoch = epoch
            epoch_time = max(1e-6, time.time() - epoch_start)
            avg_loss = float(running_loss_t.item()) / max(1, num_batches)
            imgs_per_sec = (num_batches * args.batch_size) / epoch_time
            current_lr = optimizer.param_groups[0]["lr"]

            if avg_loss < best_loss:
                best_loss = avg_loss

            history.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(avg_loss, 5),
                    "lr": round(current_lr, 7),
                    "sec": round(epoch_time, 2),
                    "imgs_per_sec": round(imgs_per_sec, 1),
                }
            )

            hit_deadline = (deadline is not None) and (time.time() >= deadline)
            is_final = (epoch == target_epochs) or hit_deadline

            sample_note = ""
            should_sample = (
                epoch in (1, 2, 3)
                or (epoch % args.sample_every == 0)
                or is_final
            )
            if should_sample:
                sample_prefix = "" if save_name == "latest.pt" else Path(save_name).stem
                sample_path = generate_validation_grid(
                    model=ema.shadow,
                    flow=flow,
                    device=device,
                    epoch=epoch,
                    steps=args.sample_steps,
                    cfg_scale=args.sample_cfg,
                    prefix=sample_prefix,
                )
                sample_note = f" | saved {sample_path.name}"

            ckpt_payload = {
                "config": config.to_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_loss": best_loss,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history[-500:],
            }

            if (epoch % args.save_every == 0) or is_final or (epoch == 1):
                save_checkpoint_atomic(ckpt_payload, primary_ckpt_path)
            if save_name == "latest.pt" and ((epoch % args.archive_every == 0) or is_final):
                save_checkpoint_atomic(ckpt_payload, CHECKPOINT_DIR / f"epoch_{epoch:04d}.pt")

            write_training_log(build_log_payload("running", epoch, avg_loss, imgs_per_sec))

            if deadline is not None:
                rem_sec = max(0.0, deadline - time.time())
                eta_label = f"Left {rem_sec / 60:.1f}m"
            else:
                remaining_epochs = target_epochs - epoch
                eta_label = f"ETA {(remaining_epochs * epoch_time) / 60:.1f}m"

            print(
                f"Epoch {epoch:03d}/{target_epochs:03d} | "
                f"loss {avg_loss:.4f} | "
                f"lr {current_lr:.2e} | "
                f"{imgs_per_sec:6.0f} img/s | "
                f"{epoch_time:4.1f}s | "
                f"{eta_label}{sample_note}",
                flush=True,
            )

            if hit_deadline:
                print(f"[LittleDiff] Reached {args.max_minutes:.0f}-minute training budget cleanly at epoch {epoch}.", flush=True)
                break

        write_training_log(
            build_log_payload(
                "completed",
                completed_epoch,
                history[-1]["loss"] if history else None,
                history[-1]["imgs_per_sec"] if history else 0.0,
            )
        )
        print(f"[LittleDiff] Training finished in {(time.time() - train_start_time) / 60:.1f} minutes.")
    except KeyboardInterrupt:
        print("\n[LittleDiff] Interrupted by user. Saving latest checkpoint...")
        last_epoch = history[-1]["epoch"] if history else start_epoch
        ckpt_payload = {
            "config": config.to_dict(),
            "epoch": last_epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history[-500:],
        }
        save_checkpoint_atomic(ckpt_payload, primary_ckpt_path)
        write_training_log(
            build_log_payload(
                "stopped",
                last_epoch,
                history[-1]["loss"] if history else None,
                history[-1]["imgs_per_sec"] if history else 0.0,
            )
        )
        print(f"[LittleDiff] Saved {primary_ckpt_path.name} safely.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LittleDiff Rectified Flow image AI from scratch.")
    p.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "cifar100", "stl10", "tiny_imagenet", "pets_special", "drawings", "anime", "paintings", "mega_mix", "custom"],
    )
    p.add_argument("--data_dir", type=str, default=None, help="Directory for dataset cache or custom image folder")
    p.add_argument("--image_size", type=int, default=32)
    p.add_argument("--model_size", type=str, default="base", choices=["base", "medium", "large", "xl", "ultra"])
    p.add_argument("--save_name", type=str, default="", help="Checkpoint filename inside checkpoints/ (default auto)")
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--add_epochs", type=int, default=0, help="If >0, train this many additional epochs beyond checkpoint")
    p.add_argument("--max_minutes", type=float, default=0.0, help="If >0, stop cleanly after this many wall-clock minutes")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps for larger models")
    p.add_argument("--epoch_samples", type=int, default=50000, help="Images per checkpoint epoch on huge datasets (0 = full dataset)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--cfg_drop", type=float, default=0.12)
    p.add_argument("--sample_every", type=int, default=5)
    p.add_argument("--sample_steps", type=int, default=32)
    p.add_argument("--sample_cfg", type=float, default=3.0)
    p.add_argument("--save_every", type=int, default=2)
    p.add_argument("--archive_every", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--resume", type=str, default="latest", help="'latest', path to .pt, or '' to start fresh")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
