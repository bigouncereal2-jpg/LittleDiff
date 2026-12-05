import argparse
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import load_stl10_fast_tensors

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_UPSCALER_PATH = ROOT_DIR / "checkpoints" / "upscaler_2x.pt"


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class RCAB(nn.Module):
    def __init__(self, channels: int, res_scale: float = 0.2):
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            ChannelAttention(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class SuperResNet2x(nn.Module):
    def __init__(self, channels: int = 64, num_blocks: int = 10):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks

        self.head = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[RCAB(channels) for _ in range(num_blocks)])
        self.trunk_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.up_conv = nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(2)
        self.refine = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, 3, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        h = self.head(x)
        h = h + self.trunk_conv(self.blocks(h))
        h = self.shuffle(self.up_conv(h))
        delta = self.refine(h)
        return (base + delta).clamp(-1.0, 1.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def edge_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


def laplacian_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    kernel = torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        device=pred.device,
        dtype=pred.dtype,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    lp = F.conv2d(pred, kernel, padding=1, groups=3)
    lt = F.conv2d(target, kernel, padding=1, groups=3)
    return F.l1_loss(lp, lt)


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def load_upscaler(
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Optional[SuperResNet2x]:
    path = checkpoint_path or DEFAULT_UPSCALER_PATH
    if not path.exists():
        return None
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    model = SuperResNet2x(
        channels=int(ckpt.get("channels", 64)),
        num_blocks=int(ckpt.get("num_blocks", 10)),
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def apply_target_resolution(
    images: torch.Tensor,
    target_res: int,
    upscaler: Optional[SuperResNet2x],
    device: torch.device,
) -> torch.Tensor:
    cur_h = images.shape[-1]
    target_res = int(max(8, min(512, target_res)))
    if target_res == cur_h:
        return images

    if target_res < cur_h:
        out = F.interpolate(images.float(), size=(target_res, target_res), mode="area")
        return out.clamp(-1.0, 1.0)

    x = images.to(device=device, dtype=torch.float32)
    if upscaler is not None:
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        passes = 0
        while x.shape[-1] < target_res and passes < 4:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                x = upscaler(x).float()
            passes += 1

    if x.shape[-1] != target_res:
        x = F.interpolate(x, size=(target_res, target_res), mode="bicubic", align_corners=False)
    return x.clamp(-1.0, 1.0)


def train_upscaler(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    images_u8, _, _ = load_stl10_fast_tensors(image_size=96)
    n = images_u8.shape[0]

    model = SuperResNet2x(channels=args.channels, num_blocks=args.blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * (n // args.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    print("=" * 64)
    print(f"LittleDiff From-Scratch 2x Neural Super-Resolution Training")
    print(f"  Device : {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"  Data   : STL-10 real 96x96 photos ({n:,} images, multi-scale 24->48 & 48->96)")
    print(f"  Model  : SuperResNet2x ({model.count_parameters() / 1e6:.2f}M params)")
    print(f"  Epochs : {args.epochs} | Batch {args.batch_size} | LR {args.lr:g}")
    print("=" * 64, flush=True)

    t_start = time.time()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        perm = torch.randperm(n)
        usable = (n // args.batch_size) * args.batch_size
        perm = perm[:usable].view(-1, args.batch_size)

        run_loss = 0.0
        for b_idx in range(perm.shape[0]):
            idx = perm[b_idx]
            hr = images_u8[idx].to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
            flip_mask = torch.rand(hr.shape[0], device=device) < 0.5
            if flip_mask.any():
                hr[flip_mask] = hr[flip_mask].flip(-1)

            if b_idx % 3 == 0:
                hr = F.interpolate(hr, size=(64, 64), mode="area")
            elif b_idx % 3 == 1:
                top = int(torch.randint(0, 33, (1,)).item())
                left = int(torch.randint(0, 33, (1,)).item())
                hr = hr[:, :, top : top + 64, left : left + 64]

            h_sz = hr.shape[-1]
            mode = "bicubic" if (b_idx % 2 == 0) else "area"
            if mode == "bicubic":
                lr = F.interpolate(hr, size=(h_sz // 2, h_sz // 2), mode="bicubic", align_corners=False)
            else:
                lr = F.interpolate(hr, size=(h_sz // 2, h_sz // 2), mode="area")
            if b_idx % 4 == 0:
                lr = (lr + torch.randn_like(lr) * 0.015).clamp(-1.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(lr)
                loss = (
                    charbonnier_loss(pred, hr)
                    + 0.25 * edge_gradient_loss(pred, hr)
                    + 0.12 * laplacian_loss(pred, hr)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            run_loss += float(loss.item())

        avg_loss = run_loss / max(1, perm.shape[0])
        ep_sec = time.time() - ep_t0
        print(
            f"SR Epoch {epoch:02d}/{args.epochs:02d} | loss {avg_loss:.4f} | lr {scheduler.get_last_lr()[0]:.2e} | {ep_sec:.1f}s",
            flush=True,
        )

        tmp = out_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "channels": args.channels,
                "num_blocks": args.blocks,
                "epoch": epoch,
                "loss": avg_loss,
                "model_state_dict": model.state_dict(),
            },
            tmp,
        )
        os.replace(tmp, out_path)

    print(f"[LittleDiff] Saved neural upscaler ({(time.time() - t_start) / 60:.1f}m) -> {out_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LittleDiff from-scratch 2x Neural Super-Resolution upscaler.")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--out", type=str, default=str(DEFAULT_UPSCALER_PATH))
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_upscaler(parse_args())
