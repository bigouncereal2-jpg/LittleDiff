import copy
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    Downsample,
    EMA,
    ResBlock,
    SelfAttention2d,
    SinusoidalTimeEmbedding,
    Upsample,
    _num_groups,
    slerp_noise,
    zero_init,
)

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[,.:;!?-]")


class SimpleTextTokenizer:
    def __init__(self, vocab: Optional[List[str]] = None, max_len: int = 32):
        self.max_len = int(max_len)
        if vocab is None:
            vocab = list(SPECIAL_TOKENS)
        self.itos: List[str] = list(vocab)
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.eos_id = self.stoi[EOS_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return TOKEN_PATTERN.findall(text.lower())

    @classmethod
    def build_from_texts(cls, texts: Sequence[str], max_vocab: int = 6144, min_freq: int = 2, max_len: int = 32) -> "SimpleTextTokenizer":
        counts: Counter = Counter()
        for t in texts:
            counts.update(cls.tokenize(t))
        vocab = list(SPECIAL_TOKENS)
        for tok, freq in counts.most_common():
            if freq < min_freq:
                break
            if tok in SPECIAL_TOKENS:
                continue
            vocab.append(tok)
            if len(vocab) >= max_vocab:
                break
        return cls(vocab=vocab, max_len=max_len)

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        lim = max_len or self.max_len
        tokens = self.tokenize(text)[: max(0, lim - 2)]
        ids = [self.bos_id] + [self.stoi.get(tok, self.unk_id) for tok in tokens] + [self.eos_id]
        if len(ids) < lim:
            ids.extend([self.pad_id] * (lim - len(ids)))
        return ids

    def encode_batch(self, texts: Sequence[str], device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = [self.encode(t) for t in texts]
        ids = torch.tensor(rows, dtype=torch.long, device=device)
        mask = ids != self.pad_id
        return ids, mask

    def to_dict(self) -> dict:
        return {"vocab": self.itos, "max_len": self.max_len}

    @classmethod
    def from_dict(cls, data: dict) -> "SimpleTextTokenizer":
        return cls(vocab=list(data["vocab"]), max_len=int(data.get("max_len", 32)))


@dataclass
class TextModelConfig:
    arch: str = "text_flow_unet"
    image_size: int = 32
    in_channels: int = 3
    base_channels: int = 96
    channel_mults: Tuple[int, ...] = (1, 2, 2, 2)
    num_res_blocks: int = 2
    attn_resolutions: Tuple[int, ...] = (16, 8)
    num_heads: int = 4
    dropout: float = 0.1
    vocab_size: int = 6144
    max_text_len: int = 32
    text_dim: int = 256
    text_layers: int = 4
    text_heads: int = 4

    def to_dict(self) -> dict:
        data = asdict(self)
        data["channel_mults"] = list(self.channel_mults)
        data["attn_resolutions"] = list(self.attn_resolutions)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TextModelConfig":
        return cls(
            arch=str(data.get("arch", "text_flow_unet")),
            image_size=int(data["image_size"]),
            in_channels=int(data.get("in_channels", 3)),
            base_channels=int(data["base_channels"]),
            channel_mults=tuple(data["channel_mults"]),
            num_res_blocks=int(data["num_res_blocks"]),
            attn_resolutions=tuple(data["attn_resolutions"]),
            num_heads=int(data.get("num_heads", 4)),
            dropout=float(data.get("dropout", 0.1)),
            vocab_size=int(data["vocab_size"]),
            max_text_len=int(data.get("max_text_len", 32)),
            text_dim=int(data.get("text_dim", 256)),
            text_layers=int(data.get("text_layers", 4)),
            text_heads=int(data.get("text_heads", 4)),
        )


class TextTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, l, d)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        dim: int,
        num_layers: int,
        num_heads: int,
        cond_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        self.blocks = nn.ModuleList([TextTransformerBlock(dim, num_heads, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.pool_score = nn.Linear(dim, 1)
        self.to_cond = nn.Sequential(
            nn.Linear(dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, token_ids: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l = token_ids.shape
        x = self.token_emb(token_ids) + self.pos_emb[:, :l, :].to(self.token_emb.weight.dtype)

        attn_mask = None
        if token_mask is not None:
            attn_mask = token_mask[:, None, None, :]

        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.final_norm(x)

        scores = self.pool_score(x).squeeze(-1)
        if token_mask is not None:
            scores = scores.masked_fill(~token_mask, -1e4)
        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype).unsqueeze(-1)
        pooled_raw = (x * weights).sum(dim=1)
        pooled_cond = self.to_cond(pooled_raw)
        return x, pooled_cond, pooled_raw


class CrossAttention2d(nn.Module):
    def __init__(self, channels: int, context_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        if channels % num_heads != 0:
            self.num_heads = 1
            self.head_dim = channels
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.context_norm = nn.LayerNorm(context_dim)
        self.to_q = nn.Conv2d(channels, channels, kernel_size=1)
        self.to_kv = nn.Linear(context_dim, channels * 2)
        self.proj = zero_init(nn.Conv2d(channels, channels, kernel_size=1))

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.to_q(self.norm(x))
        q = q.reshape(b, self.num_heads, self.head_dim, h * w).transpose(2, 3).contiguous()

        ctx = self.context_norm(context)
        l = ctx.shape[1]
        kv = self.to_kv(ctx).reshape(b, l, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).contiguous()
        k, v = kv[0], kv[1]

        attn_mask = context_mask[:, None, None, :] if context_mask is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(2, 3).reshape(b, c, h, w)
        return x + self.proj(out)


class TextFlowUNet(nn.Module):
    def __init__(self, config: TextModelConfig):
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

        self.text_encoder = TextEncoder(
            vocab_size=config.vocab_size,
            max_len=config.max_text_len,
            dim=config.text_dim,
            num_layers=config.text_layers,
            num_heads=config.text_heads,
            cond_dim=cond_dim,
            dropout=config.dropout,
        )

        self.in_conv = nn.Conv2d(config.in_channels, base_ch, kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        self.down_cross = nn.ModuleList()
        self.down_samples = nn.ModuleList()

        skip_channels: List[int] = [base_ch]
        ch = base_ch
        res = config.image_size

        for level, mult in enumerate(config.channel_mults):
            out_ch = base_ch * mult
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            level_cross = nn.ModuleList()
            for _ in range(config.num_res_blocks):
                level_blocks.append(ResBlock(ch, out_ch, cond_dim, config.dropout))
                if res in attn_set:
                    level_attns.append(SelfAttention2d(out_ch, config.num_heads))
                    level_cross.append(CrossAttention2d(out_ch, config.text_dim, config.num_heads))
                else:
                    level_attns.append(nn.Identity())
                    level_cross.append(nn.Identity())
                ch = out_ch
                skip_channels.append(ch)
            self.down_blocks.append(level_blocks)
            self.down_attns.append(level_attns)
            self.down_cross.append(level_cross)

            if level < len(config.channel_mults) - 1:
                self.down_samples.append(Downsample(ch))
                res //= 2
                skip_channels.append(ch)
            else:
                self.down_samples.append(nn.Identity())

        self.mid_block1 = ResBlock(ch, ch, cond_dim, config.dropout)
        self.mid_attn = SelfAttention2d(ch, config.num_heads)
        self.mid_cross = CrossAttention2d(ch, config.text_dim, config.num_heads)
        self.mid_block2 = ResBlock(ch, ch, cond_dim, config.dropout)

        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        self.up_cross = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for level, mult in reversed(list(enumerate(config.channel_mults))):
            out_ch = base_ch * mult
            level_blocks = nn.ModuleList()
            level_attns = nn.ModuleList()
            level_cross = nn.ModuleList()
            for _ in range(config.num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                level_blocks.append(ResBlock(ch + skip_ch, out_ch, cond_dim, config.dropout))
                if res in attn_set:
                    level_attns.append(SelfAttention2d(out_ch, config.num_heads))
                    level_cross.append(CrossAttention2d(out_ch, config.text_dim, config.num_heads))
                else:
                    level_attns.append(nn.Identity())
                    level_cross.append(nn.Identity())
                ch = out_ch
            self.up_blocks.append(level_blocks)
            self.up_attns.append(level_attns)
            self.up_cross.append(level_cross)

            if level > 0:
                self.up_samples.append(Upsample(ch))
                res *= 2
            else:
                self.up_samples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(_num_groups(ch), ch)
        self.out_conv = zero_init(nn.Conv2d(ch, config.in_channels, kernel_size=3, padding=1))

        self.clip_img_encoder = nn.Sequential(
            nn.Conv2d(config.in_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, config.text_dim, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(config.text_dim, config.text_dim),
        )
        self.clip_logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_text(self, token_ids: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.text_encoder(token_ids, token_mask=token_mask)

    def forward_with_context(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_tokens: torch.Tensor,
        text_pooled_cond: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_dtype = self.in_conv.weight.dtype
        t_emb = self.time_embed[0](t).to(target_dtype)
        t_cond = self.time_embed[3](self.time_embed[2](self.time_embed[1](t_emb)))
        cond = t_cond + text_pooled_cond.to(target_dtype)

        h = self.in_conv(x)
        skips: List[torch.Tensor] = [h]

        for level, (blocks, attns, crosses, downsample) in enumerate(
            zip(self.down_blocks, self.down_attns, self.down_cross, self.down_samples)
        ):
            for block, attn, cross in zip(blocks, attns, crosses):
                h = block(h, cond)
                h = attn(h)
                if not isinstance(cross, nn.Identity):
                    h = cross(h, text_tokens, text_mask)
                skips.append(h)
            if level < len(self.down_blocks) - 1:
                h = downsample(h)
                skips.append(h)

        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_cross(h, text_tokens, text_mask)
        h = self.mid_block2(h, cond)

        for level, (blocks, attns, crosses, upsample) in enumerate(
            zip(self.up_blocks, self.up_attns, self.up_cross, self.up_samples)
        ):
            for block, attn, cross in zip(blocks, attns, crosses):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = block(h, cond)
                h = attn(h)
                if not isinstance(cross, nn.Identity):
                    h = cross(h, text_tokens, text_mask)
            if level < len(self.up_blocks) - 1:
                h = upsample(h)

        return self.out_conv(F.silu(self.out_norm(h)))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        text_tokens, text_cond, _ = self.encode_text(token_ids, token_mask=token_mask)
        return self.forward_with_context(x, t, text_tokens, text_cond, text_mask=token_mask)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TextRectifiedFlow:
    def __init__(self, cfg_drop_prob: float = 0.14, logit_normal_std: float = 1.0, clip_weight: float = 0.06):
        self.cfg_drop_prob = cfg_drop_prob
        self.logit_normal_std = logit_normal_std
        self.clip_weight = clip_weight

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        u = torch.randn(batch_size, device=device) * self.logit_normal_std
        return torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)

    def training_loss(
        self,
        model: TextFlowUNet,
        x1: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        null_ids: torch.Tensor,
        null_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x1.shape[0]
        device = x1.device
        t = self.sample_timesteps(b, device)
        x0 = torch.randn_like(x1)
        t_view = t.to(x1.dtype).view(b, 1, 1, 1)
        xt = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        drop_mask = torch.rand(b, device=device) < self.cfg_drop_prob
        ids_in = torch.where(drop_mask.unsqueeze(1), null_ids.expand(b, -1), token_ids)
        mask_in = torch.where(drop_mask.unsqueeze(1), null_mask.expand(b, -1), token_mask)

        text_tokens, text_cond, text_raw = model.encode_text(ids_in, token_mask=mask_in)
        pred_v = model.forward_with_context(xt, t, text_tokens, text_cond, text_mask=mask_in)
        flow_loss = F.mse_loss(pred_v, target_v)

        clip_loss = torch.zeros((), device=device, dtype=torch.float32)
        if self.clip_weight > 0.0:
            keep = ~drop_mask
            if keep.sum() >= 4:
                img_feat = F.normalize(model.clip_img_encoder(x1[keep]).float(), dim=-1)
                txt_feat = F.normalize(text_raw[keep].float(), dim=-1)
                scale = model.clip_logit_scale.exp().clamp(1.0, 50.0).float()
                logits = scale * (img_feat @ txt_feat.t())
                targets = torch.arange(logits.shape[0], device=device)
                clip_loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))

        total_loss = flow_loss.float() + self.clip_weight * clip_loss
        return total_loss, flow_loss.detach().float(), clip_loss.detach().float()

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
        model: TextFlowUNet,
        tokenizer: SimpleTextTokenizer,
        prompts: Sequence[str],
        device: torch.device,
        negative_prompt: str = "",
        steps: int = 32,
        cfg_scale: float = 4.5,
        cfg_interval: Tuple[float, float] = (0.05, 0.95),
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
        step_callback: Optional[Callable[[int, int, float, torch.Tensor], None]] = None,
        live_preview_mode: str = "xt",
        precomputed_cond: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[float, torch.Tensor]]]:
        model.eval()
        cfg = model.config
        num_samples = len(prompts) if precomputed_cond is None else precomputed_cond[0].shape[0]

        generator = torch.Generator(device=device)
        if seed is not None:
            generator.manual_seed(int(seed))
        else:
            generator.seed()

        if init_noise is not None:
            noise = init_noise.to(device=device, dtype=torch.float32)
            num_samples = noise.shape[0]
        elif variation_base_seed is not None:
            base_gen = torch.Generator(device=device).manual_seed(int(variation_base_seed))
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

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if precomputed_cond is not None:
                pos_tok, pos_cond, pos_mask = precomputed_cond
            else:
                pos_ids, pos_mask = tokenizer.encode_batch(prompts, device=device)
                pos_tok, pos_cond, _ = model.encode_text(pos_ids, token_mask=pos_mask)

            neg_list = [negative_prompt] * num_samples
            neg_ids, neg_mask = tokenizer.encode_batch(neg_list, device=device)
            neg_tok, neg_cond, _ = model.encode_text(neg_ids, token_mask=neg_mask)

        cat_tok = torch.cat([pos_tok, neg_tok], dim=0)
        cat_cond = torch.cat([pos_cond, neg_cond], dim=0)
        cat_mask = torch.cat([pos_mask, neg_mask], dim=0)
        cfg_lo, cfg_hi = cfg_interval

        def predict_v(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            t_batch = torch.full((num_samples,), t_val, device=device, dtype=torch.float32)
            in_interval = (t_val >= cfg_lo) and (t_val <= cfg_hi)
            eff_cfg = cfg_scale if in_interval else 1.0
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if eff_cfg != 1.0:
                    x_cat = torch.cat([x_in, x_in], dim=0)
                    t_cat = torch.cat([t_batch, t_batch], dim=0)
                    v_pos, v_neg = model.forward_with_context(x_cat, t_cat, cat_tok, cat_cond, text_mask=cat_mask).chunk(2, dim=0)
                    return (v_neg + eff_cfg * (v_pos - v_neg)).float()
                return model.forward_with_context(x_in, t_batch, pos_tok, pos_cond, text_mask=pos_mask).float()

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
            init_vis = (mask * x + (1.0 - mask) * ref) if (mask is not None and ref is not None) else x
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
                vis = x1_pred if (live_preview_mode == "x1" and i < steps - 1) else x
                if mask is not None and ref is not None:
                    vis = mask * vis + (1.0 - mask) * ref
                step_callback(i + 1, steps, t_nxt, vis.detach().clamp(-1.0, 1.0).cpu())

        return x.clamp(-1.0, 1.0), frames

    @torch.inference_mode()
    def sample_morph(
        self,
        model: TextFlowUNet,
        tokenizer: SimpleTextTokenizer,
        device: torch.device,
        prompt_a: str,
        prompt_b: str,
        seed_a: int,
        seed_b: int,
        num_frames: int = 12,
        steps: int = 32,
        cfg_scale: float = 4.5,
        solver: str = "heun",
        negative_prompt: str = "",
    ) -> torch.Tensor:
        cfg = model.config
        num_frames = max(3, min(20, int(num_frames)))
        gen_a = torch.Generator(device=device).manual_seed(int(seed_a))
        gen_b = torch.Generator(device=device).manual_seed(int(seed_b))
        za = torch.randn((1, cfg.in_channels, cfg.image_size, cfg.image_size), generator=gen_a, device=device)
        zb = torch.randn((1, cfg.in_channels, cfg.image_size, cfg.image_size), generator=gen_b, device=device)

        alphas = torch.linspace(0.0, 1.0, num_frames).tolist()
        noises = torch.cat([slerp_noise(za, zb, a) for a in alphas], dim=0)

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            ids_ab, mask_ab = tokenizer.encode_batch([prompt_a, prompt_b], device=device)
            tok_ab, cond_ab, _ = model.encode_text(ids_ab, token_mask=mask_ab)

        interp_tok = torch.stack([(1.0 - a) * tok_ab[0] + a * tok_ab[1] for a in alphas], dim=0)
        interp_cond = torch.stack([(1.0 - a) * cond_ab[0] + a * cond_ab[1] for a in alphas], dim=0)
        interp_mask = (mask_ab[0] | mask_ab[1]).unsqueeze(0).expand(num_frames, -1)

        samples, _ = self.sample(
            model=model,
            tokenizer=tokenizer,
            prompts=[prompt_a] * num_frames,
            device=device,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg_scale=cfg_scale,
            solver=solver,
            init_noise=noises,
            precomputed_cond=(interp_tok, interp_cond, interp_mask),
        )
        return samples


def load_text_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    use_ema: bool = True,
) -> Tuple[TextFlowUNet, SimpleTextTokenizer, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = TextModelConfig.from_dict(ckpt["config"])
    tokenizer = SimpleTextTokenizer.from_dict(ckpt["tokenizer"])
    model = TextFlowUNet(config)
    if use_ema and "ema_state_dict" in ckpt:
        model.load_state_dict(ckpt["ema_state_dict"])
    else:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model = model.to(device)
    return model, tokenizer, ckpt
