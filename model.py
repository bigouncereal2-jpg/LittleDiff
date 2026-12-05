import copy
import math
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    image_size: int = 32
    in_channels: int = 3
    base_channels: int = 64
    channel_mults: Tuple[int, ...] = (1, 2, 2, 2)
    num_res_blocks: int = 2
    attn_resolutions: Tuple[int, ...] = (8,)
    num_heads: int = 4
    dropout: float = 0.1
    num_classes: int = 10
    class_names: Tuple[str, ...] = (
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["channel_mults"] = list(self.channel_mults)
        data["attn_resolutions"] = list(self.attn_resolutions)
        data["class_names"] = list(self.class_names)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(
            image_size=int(data["image_size"]),
            in_channels=int(data.get("in_channels", 3)),
            base_channels=int(data["base_channels"]),
            channel_mults=tuple(data["channel_mults"]),
            num_res_blocks=int(data["num_res_blocks"]),
            attn_resolutions=tuple(data["attn_resolutions"]),
            num_heads=int(data.get("num_heads", 4)),
            dropout=float(data.get("dropout", 0.1)),
            num_classes=int(data["num_classes"]),
            class_names=tuple(data.get("class_names", ())),
        )


def _num_groups(channels: int, max_groups: int = 32) -> int:
    for g in (max_groups, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


def zero_init(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        device = t.device
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_ch * 2),
        )

        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_init(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1))

        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale_shift = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        if channels % num_heads != 0:
            self.num_heads = 1
            self.head_dim = channels
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = zero_init(nn.Conv2d(channels, channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, h * w).permute(1, 0, 2, 4, 3).contiguous()
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        out = out.transpose(2, 3).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class FlowUNet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        base_ch = config.base_channels
        cond_dim = base_ch * 4
        attn_set = set(config.attn_resolutions)

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(base_ch),
            nn.Linear(base_ch, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.null_class_id = config.num_classes
        self.class_embed = nn.Embedding(config.num_classes + 1, cond_dim)

        self.in_conv = nn.Conv2d(config.in_channels, base_ch, kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        self.down_samples = nn.ModuleList()

        skip_channels: List[int] = [base_ch]
        ch = base_ch
        res = config.image_size

        for level, mult in enumerate(config.channel_mults):
            out_ch = base_ch * mult
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            for _ in range(config.num_res_blocks):
                level_blocks.append(ResBlock(ch, out_ch, cond_dim, config.dropout))
                level_attns.append(
                    SelfAttention2d(out_ch, config.num_heads) if res in attn_set else nn.Identity()
                )
                ch = out_ch
                skip_channels.append(ch)
            self.down_blocks.append(level_blocks)
            self.down_attns.append(level_attns)

            if level < len(config.channel_mults) - 1:
                self.down_samples.append(Downsample(ch))
                res //= 2
                skip_channels.append(ch)
            else:
                self.down_samples.append(nn.Identity())

        self.mid_block1 = ResBlock(ch, ch, cond_dim, config.dropout)
        self.mid_attn = SelfAttention2d(ch, config.num_heads)
        self.mid_block2 = ResBlock(ch, ch, cond_dim, config.dropout)

        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for level, mult in reversed(list(enumerate(config.channel_mults))):
            out_ch = base_ch * mult
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            for _ in range(config.num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                level_blocks.append(ResBlock(ch + skip_ch, out_ch, cond_dim, config.dropout))
                level_attns.append(
                    SelfAttention2d(out_ch, config.num_heads) if res in attn_set else nn.Identity()
                )
                ch = out_ch
            self.up_blocks.append(level_blocks)
            self.up_attns.append(level_attns)

            if level > 0:
                self.up_samples.append(Upsample(ch))
                res *= 2
            else:
                self.up_samples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(_num_groups(ch), ch)
        self.out_conv = zero_init(nn.Conv2d(ch, config.in_channels, kernel_size=3, padding=1))

    def encode_condition(
        self,
        t: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_dtype = self.class_embed.weight.dtype
        t_emb = self.time_embed[0](t).to(target_dtype)
        cond = self.time_embed[3](self.time_embed[2](self.time_embed[1](t_emb)))
        if class_weights is not None:
            cond = cond + class_weights.to(target_dtype) @ self.class_embed.weight
        else:
            if y is None:
                y = torch.full((t.shape[0],), self.null_class_id, device=t.device, dtype=torch.long)
            cond = cond + self.class_embed(y)
        return cond

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond = self.encode_condition(t, y=y, class_weights=class_weights)

        h = self.in_conv(x)
        skips: List[torch.Tensor] = [h]

        for level, (blocks, attns, downsample) in enumerate(
            zip(self.down_blocks, self.down_attns, self.down_samples)
        ):
            for block, attn in zip(blocks, attns):
                h = block(h, cond)
                h = attn(h)
                skips.append(h)
            if level < len(self.down_blocks) - 1:
                h = downsample(h)
                skips.append(h)

        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)

        for level, (blocks, attns, upsample) in enumerate(
            zip(self.up_blocks, self.up_attns, self.up_samples)
        ):
            for block, attn in zip(blocks, attns):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = block(h, cond)
                h = attn(h)
            if level < len(self.up_blocks) - 1:
                h = upsample(h)

        return self.out_conv(F.silu(self.out_norm(h)))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self._shadow_params = [p for p in self.shadow.parameters() if p.dtype.is_floating_point]

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        alpha = 1.0 - d
        src_params = [p.detach() for p in model.parameters() if p.dtype.is_floating_point]
        if len(src_params) == len(self._shadow_params) and src_params and src_params[0].dtype == self._shadow_params[0].dtype:
            torch._foreach_lerp_(self._shadow_params, src_params, alpha)
            for sb, mb in zip(self.shadow.buffers(), model.buffers()):
                sb.copy_(mb)
            return
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(v.dtype), alpha=alpha)
            else:
                v.copy_(src)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.shadow.load_state_dict(state_dict)
        self._shadow_params = [p for p in self.shadow.parameters() if p.dtype.is_floating_point]


def slerp_noise(z0: torch.Tensor, z1: torch.Tensor, alpha: float) -> torch.Tensor:
    a = float(max(0.0, min(1.0, alpha)))
    if a <= 0.0:
        return z0.clone()
    if a >= 1.0:
        return z1.clone()
    flat0 = z0.flatten(1)
    flat1 = z1.flatten(1)
    n0 = flat0.norm(dim=1, keepdim=True).clamp(min=1e-8)
    n1 = flat1.norm(dim=1, keepdim=True).clamp(min=1e-8)
    dot = ((flat0 / n0) * (flat1 / n1)).sum(dim=1, keepdim=True).clamp(-0.9999, 0.9999)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp(min=1e-6)
    s0 = torch.sin((1.0 - a) * omega) / sin_omega
    s1 = torch.sin(a * omega) / sin_omega
    mixed = s0 * flat0 + s1 * flat1
    return mixed.view_as(z0)


class RectifiedFlow:
    def __init__(self, cfg_drop_prob: float = 0.12, logit_normal_std: float = 1.0):
        self.cfg_drop_prob = cfg_drop_prob
        self.logit_normal_std = logit_normal_std

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        u = torch.randn(batch_size, device=device) * self.logit_normal_std
        t = torch.sigmoid(u)
        return t.clamp(1e-4, 1.0 - 1e-4)

    def training_loss(
        self,
        model: FlowUNet,
        x1: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = x1.shape[0]
        device = x1.device
        t = self.sample_timesteps(b, device)
        x0 = torch.randn_like(x1)

        t_view = t.to(x1.dtype).view(b, 1, 1, 1)
        xt = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        if y is None or model.config.num_classes <= 0:
            y_in = torch.full((b,), model.null_class_id, device=device, dtype=torch.long)
        else:
            drop_mask = torch.rand(b, device=device) < self.cfg_drop_prob
            y_in = torch.where(drop_mask, torch.full_like(y, model.null_class_id), y)

        pred_v = model(xt, t, y=y_in)
        return F.mse_loss(pred_v, target_v)

    @staticmethod
    def build_time_schedule(t_start: float, steps: int, time_shift: float, device: torch.device) -> torch.Tensor:
        u = torch.linspace(0.0, 1.0, steps + 1, device=device)
        s = float(max(0.2, min(4.0, time_shift)))
        if abs(s - 1.0) > 1e-4:
            u = (s * u) / (1.0 + (s - 1.0) * u)
        ts = t_start + (1.0 - t_start) * u
        ts[0] = t_start
        ts[-1] = 1.0
        return ts

    @torch.inference_mode()
    def sample(
        self,
        model: FlowUNet,
        num_samples: int,
        device: torch.device,
        class_ids: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        class_weights: Optional[torch.Tensor] = None,
        neg_class_ids: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        neg_scale: float = 0.0,
        steps: int = 32,
        cfg_scale: float = 3.0,
        cfg_interval: Tuple[float, float] = (0.08, 0.94),
        time_shift: float = 1.0,
        solver: str = "heun",
        seed: Optional[int] = None,
        init_noise: Optional[torch.Tensor] = None,
        variation_base_seed: Optional[int] = None,
        variation_index: int = 0,
        variation_strength: float = 0.35,
        init_image: Optional[torch.Tensor] = None,
        strength: float = 1.0,
        inpaint_mask: Optional[torch.Tensor] = None,
        capture_frames: int = 0,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        step_callback: Optional[Callable[[int, int, float, torch.Tensor], None]] = None,
        live_preview_mode: str = "xt",
    ) -> Tuple[torch.Tensor, List[Tuple[float, torch.Tensor]]]:
        model.eval()
        cfg = model.config
        generator = torch.Generator(device=device)
        if seed is not None:
            generator.manual_seed(int(seed))
        else:
            generator.seed()

        if init_noise is not None:
            noise = init_noise.to(device=device, dtype=torch.float32)
            num_samples = noise.shape[0]
        elif variation_base_seed is not None:
            base_gen = torch.Generator(device=device)
            base_gen.manual_seed(int(variation_base_seed))
            base_batch = torch.randn(
                (max(1, variation_index + 1), cfg.in_channels, cfg.image_size, cfg.image_size),
                generator=base_gen,
                device=device,
            )
            base_z = base_batch[variation_index : variation_index + 1].expand(num_samples, -1, -1, -1)
            fresh_z = torch.randn(
                (num_samples, cfg.in_channels, cfg.image_size, cfg.image_size),
                generator=generator,
                device=device,
            )
            noise = slerp_noise(base_z, fresh_z, variation_strength)
        else:
            noise = torch.randn(
                (num_samples, cfg.in_channels, cfg.image_size, cfg.image_size),
                generator=generator,
                device=device,
            )

        mask = None
        ref = None
        if init_image is not None:
            ref = init_image.to(device=device, dtype=torch.float32)
            if ref.shape[0] == 1 and num_samples > 1:
                ref = ref.expand(num_samples, -1, -1, -1)

        if inpaint_mask is not None and ref is not None:
            mask = inpaint_mask.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            if mask.shape[0] == 1 and num_samples > 1:
                mask = mask.expand(num_samples, -1, -1, -1)
            t_start = 0.0
            bg_noise = noise.clone()
            x = noise.clone()
        elif ref is not None:
            strength = float(max(0.05, min(1.0, strength)))
            t_start = 1.0 - strength
            bg_noise = None
            x = (1.0 - t_start) * noise + t_start * ref
        else:
            t_start = 0.0
            bg_noise = None
            x = noise

        uncond_y = torch.full((num_samples,), model.null_class_id, device=device, dtype=torch.long)
        cond_y = None
        cond_weights = None
        neg_y = None

        if class_weights is not None:
            cond_weights = class_weights.to(device=device, dtype=torch.float32)
            if cond_weights.dim() == 1:
                cond_weights = cond_weights.unsqueeze(0).expand(num_samples, -1)
            uncond_weights = torch.zeros_like(cond_weights)
            uncond_weights[:, model.null_class_id] = 1.0
        else:
            uncond_weights = None
            if class_ids is not None and cfg.num_classes > 0:
                if isinstance(class_ids, int):
                    cond_y = torch.full((num_samples,), class_ids, device=device, dtype=torch.long)
                elif isinstance(class_ids, torch.Tensor):
                    cond_y = class_ids.to(device=device, dtype=torch.long)
                else:
                    cond_y = torch.tensor(list(class_ids), device=device, dtype=torch.long)

        if neg_class_ids is not None and neg_scale > 0.0 and cfg.num_classes > 0:
            if isinstance(neg_class_ids, int):
                neg_y = torch.full((num_samples,), neg_class_ids, device=device, dtype=torch.long)
            elif isinstance(neg_class_ids, torch.Tensor):
                neg_y = neg_class_ids.to(device=device, dtype=torch.long)
            else:
                neg_y = torch.tensor(list(neg_class_ids), device=device, dtype=torch.long)

        has_cond = (cond_y is not None) or (cond_weights is not None)
        has_neg = (neg_y is not None) and (neg_scale > 0.0)
        cfg_lo, cfg_hi = cfg_interval
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        def predict_v(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            t_batch = torch.full((num_samples,), t_val, device=device, dtype=torch.float32)
            in_interval = (t_val >= cfg_lo) and (t_val <= cfg_hi)
            eff_cfg = cfg_scale if (has_cond and in_interval) else 1.0
            eff_neg = neg_scale if (has_neg and in_interval) else 0.0

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if eff_cfg != 1.0 or eff_neg > 0.0:
                    if cond_weights is not None:
                        if eff_neg > 0.0:
                            neg_w = torch.zeros_like(cond_weights)
                            neg_w.scatter_(1, neg_y.unsqueeze(1), 1.0)
                            x_cat = torch.cat([x_in, x_in, x_in], dim=0)
                            t_cat = torch.cat([t_batch, t_batch, t_batch], dim=0)
                            w_cat = torch.cat([cond_weights, uncond_weights, neg_w], dim=0)
                            v_cond, v_uncond, v_neg = model(x_cat, t_cat, class_weights=w_cat).chunk(3, dim=0)
                            return (v_uncond + eff_cfg * (v_cond - v_uncond) - eff_neg * (v_neg - v_uncond)).float()
                        x_cat = torch.cat([x_in, x_in], dim=0)
                        t_cat = torch.cat([t_batch, t_batch], dim=0)
                        w_cat = torch.cat([cond_weights, uncond_weights], dim=0)
                        v_cond, v_uncond = model(x_cat, t_cat, class_weights=w_cat).chunk(2, dim=0)
                        return (v_uncond + eff_cfg * (v_cond - v_uncond)).float()
                    else:
                        if eff_neg > 0.0 and cond_y is not None:
                            x_cat = torch.cat([x_in, x_in, x_in], dim=0)
                            t_cat = torch.cat([t_batch, t_batch, t_batch], dim=0)
                            y_cat = torch.cat([cond_y, uncond_y, neg_y], dim=0)
                            v_cond, v_uncond, v_neg = model(x_cat, t_cat, y=y_cat).chunk(3, dim=0)
                            return (v_uncond + eff_cfg * (v_cond - v_uncond) - eff_neg * (v_neg - v_uncond)).float()
                        if eff_neg > 0.0 and cond_y is None:
                            x_cat = torch.cat([x_in, x_in], dim=0)
                            t_cat = torch.cat([t_batch, t_batch], dim=0)
                            y_cat = torch.cat([uncond_y, neg_y], dim=0)
                            v_uncond, v_neg = model(x_cat, t_cat, y=y_cat).chunk(2, dim=0)
                            return (v_uncond - eff_neg * (v_neg - v_uncond)).float()
                        x_cat = torch.cat([x_in, x_in], dim=0)
                        t_cat = torch.cat([t_batch, t_batch], dim=0)
                        y_cat = torch.cat([cond_y, uncond_y], dim=0)
                        v_cond, v_uncond = model(x_cat, t_cat, y=y_cat).chunk(2, dim=0)
                        return (v_uncond + eff_cfg * (v_cond - v_uncond)).float()
                else:
                    if cond_weights is not None:
                        return model(x_in, t_batch, class_weights=cond_weights).float()
                    return model(x_in, t_batch, y=cond_y if cond_y is not None else uncond_y).float()

        steps = max(1, int(steps))
        ts = self.build_time_schedule(t_start, steps, time_shift, device)

        frames: List[Tuple[float, torch.Tensor]] = []
        frame_indices = set()
        if capture_frames > 0:
            if capture_frames >= steps + 1:
                frame_indices = set(range(steps + 1))
            else:
                for idx in torch.linspace(0, steps, capture_frames).round().long().tolist():
                    frame_indices.add(idx)
            if 0 in frame_indices:
                frames.append((float(ts[0].item()), x.detach().clamp(-1.0, 1.0).cpu()))

        if step_callback is not None:
            init_vis = x
            if mask is not None and ref is not None:
                init_vis = mask * x + (1.0 - mask) * ref
            step_callback(0, steps, float(ts[0].item()), init_vis.detach().clamp(-1.0, 1.0).cpu())

        solver_name = solver.lower()
        for i in range(steps):
            t_cur = float(ts[i].item())
            t_nxt = float(ts[i + 1].item())
            dt = t_nxt - t_cur

            if mask is not None and ref is not None and bg_noise is not None:
                x_known = (1.0 - t_cur) * bg_noise + t_cur * ref
                x = mask * x + (1.0 - mask) * x_known

            v1 = predict_v(x, t_cur)
            x1_pred = x + (1.0 - t_cur) * v1
            if solver_name == "heun" and i < steps - 1:
                x_euler = x + dt * v1
                if mask is not None and ref is not None and bg_noise is not None:
                    x_known_nxt = (1.0 - t_nxt) * bg_noise + t_nxt * ref
                    x_euler = mask * x_euler + (1.0 - mask) * x_known_nxt
                v2 = predict_v(x_euler, t_nxt)
                x = x + 0.5 * dt * (v1 + v2)
            elif solver_name == "midpoint":
                t_mid = t_cur + 0.5 * dt
                x_mid = x + 0.5 * dt * v1
                if mask is not None and ref is not None and bg_noise is not None:
                    x_known_mid = (1.0 - t_mid) * bg_noise + t_mid * ref
                    x_mid = mask * x_mid + (1.0 - mask) * x_known_mid
                v_mid = predict_v(x_mid, t_mid)
                x = x + dt * v_mid
            else:
                x = x + dt * v1

            if mask is not None and ref is not None and bg_noise is not None and i == steps - 1:
                x = mask * x + (1.0 - mask) * ref

            if (i + 1) in frame_indices:
                frame_vis = x1_pred if (live_preview_mode == "x1" and i < steps - 1) else x
                frames.append((t_nxt, frame_vis.detach().clamp(-1.0, 1.0).cpu()))

            if step_callback is not None:
                if live_preview_mode == "x1" and i < steps - 1:
                    vis = x1_pred
                else:
                    vis = x
                if mask is not None and ref is not None:
                    vis = mask * vis + (1.0 - mask) * ref
                step_callback(i + 1, steps, t_nxt, vis.detach().clamp(-1.0, 1.0).cpu())

            if progress_callback is not None:
                progress_callback(i + 1, steps)

        return x.clamp(-1.0, 1.0), frames

    @torch.inference_mode()
    def sample_morph(
        self,
        model: FlowUNet,
        device: torch.device,
        class_a: Optional[int],
        class_b: Optional[int],
        seed_a: int,
        seed_b: int,
        num_frames: int = 12,
        steps: int = 32,
        cfg_scale: float = 3.2,
        solver: str = "heun",
        time_shift: float = 1.0,
    ) -> torch.Tensor:
        cfg = model.config
        num_frames = max(3, min(24, int(num_frames)))
        gen_a = torch.Generator(device=device).manual_seed(int(seed_a))
        gen_b = torch.Generator(device=device).manual_seed(int(seed_b))
        za = torch.randn((1, cfg.in_channels, cfg.image_size, cfg.image_size), generator=gen_a, device=device)
        zb = torch.randn((1, cfg.in_channels, cfg.image_size, cfg.image_size), generator=gen_b, device=device)

        alphas = torch.linspace(0.0, 1.0, num_frames).tolist()
        noises = torch.cat([slerp_noise(za, zb, a) for a in alphas], dim=0)

        weights = None
        if cfg.num_classes > 0:
            weights = torch.zeros((num_frames, cfg.num_classes + 1), device=device, dtype=torch.float32)
            idx_a = class_a if class_a is not None else model.null_class_id
            idx_b = class_b if class_b is not None else model.null_class_id
            for i, a in enumerate(alphas):
                weights[i, idx_a] += 1.0 - a
                weights[i, idx_b] += a

        samples, _ = self.sample(
            model=model,
            num_samples=num_frames,
            device=device,
            class_weights=weights,
            steps=steps,
            cfg_scale=cfg_scale,
            time_shift=time_shift,
            solver=solver,
            init_noise=noises,
        )
        return samples


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    use_ema: bool = True,
) -> Tuple[FlowUNet, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(ckpt["config"])
    model = FlowUNet(config)
    if use_ema and "ema_state_dict" in ckpt:
        model.load_state_dict(ckpt["ema_state_dict"])
    else:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(device)
    return model, ckpt
