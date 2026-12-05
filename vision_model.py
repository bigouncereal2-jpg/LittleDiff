import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from text_model import SimpleTextTokenizer


@dataclass
class VisionConfig:
    image_size: int = 64
    vocab_size: int = 6144
    max_seq_len: int = 32
    num_classes: int = 63
    class_names: Tuple[str, ...] = field(default_factory=tuple)
    d_model: int = 384
    enc_layers: int = 4
    dec_layers: int = 4
    num_heads: int = 6
    dropout: float = 0.08

    def to_dict(self) -> dict:
        return {
            "image_size": self.image_size,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "num_classes": self.num_classes,
            "class_names": list(self.class_names),
            "d_model": self.d_model,
            "enc_layers": self.enc_layers,
            "dec_layers": self.dec_layers,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VisionConfig":
        return cls(
            image_size=int(data.get("image_size", 64)),
            vocab_size=int(data.get("vocab_size", 6144)),
            max_seq_len=int(data.get("max_seq_len", 32)),
            num_classes=int(data.get("num_classes", 63)),
            class_names=tuple(data.get("class_names", ())),
            d_model=int(data.get("d_model", 384)),
            enc_layers=int(data.get("enc_layers", 4)),
            dec_layers=int(data.get("dec_layers", 4)),
            num_heads=int(data.get("num_heads", 6)),
            dropout=float(data.get("dropout", 0.08)),
        )


def make_vision_config(
    model_size: str = "medium",
    image_size: int = 64,
    vocab_size: int = 6144,
    class_names: Sequence[str] = (),
) -> VisionConfig:
    size = model_size.lower()
    if size == "base":
        d_model, enc_l, dec_l, heads = 256, 3, 3, 4
    elif size == "large":
        d_model, enc_l, dec_l, heads = 512, 5, 5, 8
    else:
        d_model, enc_l, dec_l, heads = 384, 4, 4, 6
    return VisionConfig(
        image_size=int(image_size),
        vocab_size=int(vocab_size),
        max_seq_len=32,
        num_classes=len(class_names),
        class_names=tuple(class_names),
        d_model=d_model,
        enc_layers=enc_l,
        dec_layers=dec_l,
        num_heads=heads,
    )


class ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.GroupNorm(min(32, out_ch), out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class VisionEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.08):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        h = h.transpose(1, 2).contiguous().reshape(b, n, c)
        x = x + self.proj(h)
        x = x + self.mlp(self.norm2(x))
        return x


class CaptionDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.08):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, d_model * 3)
        self.self_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, d_model * 2)
        self.cross_proj = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, vis_tokens: torch.Tensor) -> torch.Tensor:
        b, l, c = x.shape
        dp = self.dropout if self.training else 0.0

        qkv = self.self_qkv(self.norm1(x)).reshape(b, l, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        x = x + self.self_proj(h.transpose(1, 2).contiguous().reshape(b, l, c))

        cq = self.cross_q(self.norm2(x)).reshape(b, l, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        kv = self.cross_kv(vis_tokens).reshape(b, vis_tokens.shape[1], 2, self.num_heads, self.head_dim)
        ck, cv = kv.unbind(dim=2)
        ck = ck.transpose(1, 2).contiguous()
        cv = cv.transpose(1, 2).contiguous()
        ch = F.scaled_dot_product_attention(cq, ck, cv, dropout_p=dp)
        x = x + self.cross_proj(ch.transpose(1, 2).contiguous().reshape(b, l, c))

        x = x + self.mlp(self.norm3(x))
        return x


class LittleVisionNet(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        self.stem = nn.Sequential(
            ConvResBlock(3, 64, stride=2),
            ConvResBlock(64, 128, stride=2),
            ConvResBlock(128, 256, stride=2),
            ConvResBlock(256, d, stride=1),
        )
        grid_side = max(4, config.image_size // 8)
        num_patches = grid_side * grid_side
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.vis_pos = nn.Parameter(torch.randn(1, num_patches + 1, d) * 0.02)
        self.enc_blocks = nn.ModuleList(
            [VisionEncoderBlock(d, config.num_heads, config.dropout) for _ in range(config.enc_layers)]
        )
        self.vis_norm = nn.LayerNorm(d)

        self.class_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(config.dropout),
            nn.Linear(d, max(1, config.num_classes)),
        )
        self.style_head = nn.Linear(d, 2)

        self.tok_emb = nn.Embedding(config.vocab_size, d, padding_idx=0)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[0].zero_()
        self.txt_pos = nn.Parameter(torch.randn(1, config.max_seq_len, d) * 0.02)
        self.dec_blocks = nn.ModuleList(
            [CaptionDecoderBlock(d, config.num_heads, config.dropout) for _ in range(config.dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.clip_img_proj = nn.Linear(d, 256, bias=False)
        self.clip_txt_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 256, bias=False),
        )
        self.clip_logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_image(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(x)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2).contiguous()
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        if tokens.shape[1] == self.vis_pos.shape[1]:
            tokens = tokens + self.vis_pos
        else:
            pos = self.vis_pos[:, 1:, :].transpose(1, 2)
            side = int(math.isqrt(pos.shape[-1]))
            pos = F.interpolate(pos.reshape(1, c, side, side), size=(h, w), mode="bicubic", align_corners=False)
            pos = pos.flatten(2).transpose(1, 2)
            tokens = tokens + torch.cat([self.vis_pos[:, :1, :], pos], dim=1)
        for blk in self.enc_blocks:
            tokens = blk(tokens)
        tokens = self.vis_norm(tokens)
        global_feat = 0.5 * tokens[:, 0] + 0.5 * tokens[:, 1:].mean(dim=1)
        return tokens, global_feat

    def encode_text_for_clip(self, token_ids: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        emb = self.tok_emb(token_ids)
        m = token_mask.unsqueeze(-1).to(emb.dtype)
        pooled = (emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.clip_txt_proj(pooled).float(), dim=-1)

    def decode_logits(self, input_ids: torch.Tensor, vis_tokens: torch.Tensor) -> torch.Tensor:
        l = input_ids.shape[1]
        x = self.tok_emb(input_ids) + self.txt_pos[:, :l, :]
        for blk in self.dec_blocks:
            x = blk(x, vis_tokens)
        return self.lm_head(self.dec_norm(x))

    def forward(
        self,
        images: torch.Tensor,
        caption_ids: torch.Tensor,
        caption_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        vis_tokens, global_feat = self.encode_image(images)
        inp_ids = caption_ids[:, :-1]
        logits = self.decode_logits(inp_ids, vis_tokens)
        class_logits = self.class_head(global_feat)
        style_logits = self.style_head(global_feat)
        img_clip = F.normalize(self.clip_img_proj(global_feat).float(), dim=-1)
        txt_clip = self.encode_text_for_clip(caption_ids, caption_mask)
        return {
            "lm_logits": logits,
            "class_logits": class_logits,
            "style_logits": style_logits,
            "img_clip": img_clip,
            "txt_clip": txt_clip,
        }

    @torch.inference_mode()
    def generate_caption(
        self,
        vis_tokens: torch.Tensor,
        tokenizer: SimpleTextTokenizer,
        max_new_tokens: int = 24,
        beam_size: int = 4,
        temperature: float = 0.85,
        top_p: float = 0.9,
        length_penalty: float = 0.72,
    ) -> str:
        device = vis_tokens.device
        bos_id = tokenizer.bos_id
        eos_id = tokenizer.eos_id
        pad_id = tokenizer.pad_id
        unk_id = tokenizer.unk_id
        max_len = min(self.config.max_seq_len, max_new_tokens + 2)

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        if beam_size <= 1:
            seq = torch.tensor([[bos_id]], device=device, dtype=torch.long)
            for _ in range(max_len - 1):
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = self.decode_logits(seq, vis_tokens)[:, -1, :].float()
                logits[:, pad_id] = -1e9
                logits[:, bos_id] = -1e9
                logits[:, unk_id] = -1e9
                if seq.shape[1] < 4:
                    logits[:, eos_id] -= 4.0
                for prev_tok in seq[0, -2:].tolist():
                    logits[:, prev_tok] -= 2.5
                logits = logits / max(0.2, float(temperature))
                probs = F.softmax(logits, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                keep = cum <= top_p
                keep[:, 0] = True
                filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
                filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                pick = torch.multinomial(filtered, 1)
                nxt = sorted_idx.gather(-1, pick)
                seq = torch.cat([seq, nxt], dim=1)
                if int(nxt.item()) == eos_id:
                    break
            return _decode_ids_clean(seq[0].tolist(), tokenizer)

        beams: List[Tuple[List[int], float, bool]] = [([bos_id], 0.0, False)]
        for _ in range(max_len - 1):
            active = [b for b in beams if not b[2]]
            finished = [b for b in beams if b[2]]
            if not active:
                break

            inp = torch.tensor([b[0] for b in active], device=device, dtype=torch.long)
            vt = vis_tokens.expand(len(active), -1, -1)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = self.decode_logits(inp, vt)[:, -1, :].float()
            logits[:, pad_id] = -1e9
            logits[:, bos_id] = -1e9
            logits[:, unk_id] = -1e9
            if inp.shape[1] < 4:
                logits[:, eos_id] -= 5.0

            log_probs = F.log_softmax(logits, dim=-1)
            candidates: List[Tuple[List[int], float, bool]] = list(finished)
            topk_vals, topk_ids = torch.topk(log_probs, k=min(beam_size * 2, log_probs.shape[-1]), dim=-1)

            for bi, (seq_ids, score, _) in enumerate(active):
                seen_trigrams = set()
                if len(seq_ids) >= 3:
                    for k in range(len(seq_ids) - 2):
                        seen_trigrams.add((seq_ids[k], seq_ids[k + 1], seq_ids[k + 2]))
                for val, tid in zip(topk_vals[bi].tolist(), topk_ids[bi].tolist()):
                    if len(seq_ids) >= 2 and tid == seq_ids[-1]:
                        continue
                    if len(seq_ids) >= 2 and (seq_ids[-2], seq_ids[-1], tid) in seen_trigrams:
                        continue
                    new_seq = seq_ids + [tid]
                    candidates.append((new_seq, score + val, tid == eos_id))

            candidates.sort(key=lambda item: item[1] / (max(1, len(item[0]) - 1) ** length_penalty), reverse=True)
            beams = candidates[:beam_size]
            if all(b[2] for b in beams):
                break

        best_seq = max(beams, key=lambda item: item[1] / (max(1, len(item[0]) - 1) ** length_penalty))[0]
        return _decode_ids_clean(best_seq, tokenizer)

    @torch.inference_mode()
    def inspect_image(
        self,
        pil_img: Image.Image,
        tokenizer: SimpleTextTokenizer,
        device: torch.device,
        custom_labels: Optional[Sequence[str]] = None,
        beam_size: int = 4,
    ) -> dict:
        self.eval()
        orig_w, orig_h = pil_img.size
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = pil_img.convert("RGB")
        resized = rgb.resize((self.config.image_size, self.config.image_size), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            vis_tokens, global_feat = self.encode_image(tensor)
            class_logits = self.class_head(global_feat).float()[0]
            style_logits = self.style_head(global_feat).float()[0]
            img_clip = F.normalize(self.clip_img_proj(global_feat).float(), dim=-1)

        class_probs = F.softmax(class_logits, dim=-1)
        top_k = min(5, class_probs.shape[0])
        vals, idxs = torch.topk(class_probs, k=top_k)
        predictions = []
        for p_val, c_idx in zip(vals.tolist(), idxs.tolist()):
            name = self.config.class_names[c_idx] if c_idx < len(self.config.class_names) else f"class_{c_idx}"
            predictions.append({"label": name, "confidence": round(p_val * 100.0, 1)})

        style_probs = F.softmax(style_logits, dim=-1).tolist()
        style_info = {
            "label": "Drawing / Sketch" if style_probs[1] > style_probs[0] else "Photograph",
            "photo_pct": round(style_probs[0] * 100.0, 1),
            "sketch_pct": round(style_probs[1] * 100.0, 1),
        }

        caption = self.generate_caption(vis_tokens, tokenizer, beam_size=beam_size)
        alt_caption = self.generate_caption(vis_tokens, tokenizer, beam_size=1, temperature=0.82, top_p=0.9)

        custom_matches = []
        if custom_labels:
            clean_labels = [c.strip() for c in custom_labels if c and c.strip()]
            if clean_labels:
                ids, mask = tokenizer.encode_batch(clean_labels, device=device)
                txt_feats = self.encode_text_for_clip(ids, mask)
                scale = self.clip_logit_scale.exp().clamp(1.0, 35.0).float()
                sims = (scale * (img_clip @ txt_feats.t()))[0]
                probs = F.softmax(sims, dim=-1).tolist()
                raw_cos = (img_clip @ txt_feats.t())[0].tolist()
                for lbl, pr, cs in zip(clean_labels, probs, raw_cos):
                    custom_matches.append(
                        {"label": lbl, "match_pct": round(pr * 100.0, 1), "cosine": round(cs, 3)}
                    )
                custom_matches.sort(key=lambda item: item["match_pct"], reverse=True)

        visual_stats = analyze_image_visuals(rgb, orig_w, orig_h)
        return {
            "caption": caption,
            "alt_caption": alt_caption,
            "top_guess": predictions[0]["label"] if predictions else "unknown",
            "top_confidence": predictions[0]["confidence"] if predictions else 0.0,
            "predictions": predictions,
            "style": style_info,
            "custom_matches": custom_matches,
            "visuals": visual_stats,
        }


def _decode_ids_clean(ids: Sequence[int], tokenizer: SimpleTextTokenizer) -> str:
    words: List[str] = []
    for tid in ids:
        if tid == tokenizer.bos_id or tid == tokenizer.pad_id:
            continue
        if tid == tokenizer.eos_id:
            break
        if 0 <= tid < len(tokenizer.itos):
            w = tokenizer.itos[tid]
            if w not in ("<pad>", "<bos>", "<eos>", "<unk>"):
                words.append(w)
    if not words:
        return "an image"
    sent = " ".join(words)
    return sent[0].upper() + sent[1:]


def _rgb_to_name(r: float, g: float, b: float) -> str:
    mx, mn = max(r, g, b), min(r, g, b)
    sat = mx - mn
    lum = (r + g + b) / 3.0
    if lum > 0.80 and sat < 0.14:
        return "White"
    if lum < 0.18 and sat < 0.14:
        return "Black"
    if sat < 0.11:
        return "Light Gray" if lum > 0.55 else "Gray"
    if r > g + 0.12 and r > b + 0.12:
        return "Orange" if g > 0.42 else ("Pink" if b > 0.42 else "Red")
    if b > r + 0.08 and b > g + 0.04:
        return "Sky Blue" if lum > 0.58 else "Blue"
    if g > r + 0.06 and g > b + 0.06:
        return "Green"
    if r > 0.58 and g > 0.52 and b < 0.38:
        return "Yellow"
    return "Brown"


def analyze_image_visuals(rgb_img: Image.Image, orig_w: int, orig_h: int) -> dict:
    small = rgb_img.resize((48, 48), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    lum = float(arr.mean())
    sat = float((arr.max(axis=2) - arr.min(axis=2)).mean())
    brightness = "Bright" if lum > 0.62 else ("Dark" if lum < 0.32 else "Balanced")
    colorfulness = "Monochrome" if sat < 0.07 else ("Vivid" if sat > 0.34 else "Natural")

    quant = small.quantize(colors=4, method=Image.Quantize.MEDIANCUT).convert("RGB")
    colors_raw = quant.getcolors(maxcolors=256) or []
    colors_raw.sort(key=lambda item: item[0], reverse=True)
    palette = []
    total_px = sum(c[0] for c in colors_raw) or 1
    for count, (r, g, b) in colors_raw[:4]:
        palette.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "name": _rgb_to_name(r / 255.0, g / 255.0, b / 255.0),
                "pct": round((count / total_px) * 100.0, 0),
            }
        )
    return {
        "width": orig_w,
        "height": orig_h,
        "brightness": brightness,
        "colorfulness": colorfulness,
        "palette": palette,
    }


def load_vision_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[LittleVisionNet, SimpleTextTokenizer, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = VisionConfig.from_dict(ckpt["config"])
    tokenizer = SimpleTextTokenizer.from_dict(ckpt["tokenizer"])
    model = LittleVisionNet(config)
    state_dict = ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    model = model.to(device)
    return model, tokenizer, ckpt
