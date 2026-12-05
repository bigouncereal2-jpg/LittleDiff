import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from dataset import (
    _decode_pil_square,
    _download_file,
    _resize_u8_tensor,
    load_mega_mix_fast_tensors,
)

HF_FLICKR30K_SHARD_TEMPLATE = (
    "https://huggingface.co/datasets/lmms-lab-encoder/flickr30k/resolve/main/data/test-{idx:05d}-of-00009.parquet"
)

CLASS_CAPTION_TEMPLATES = {
    "airplane": ("a photo of a {col} airplane {bg}", "an airplane flying {bg}", "a {col} aircraft plane"),
    "automobile": ("a photo of a {col} car {bg}", "a {col} automobile vehicle", "a {col} sports car on a road"),
    "bird": ("a photo of a {col} bird {bg}", "a small {col} bird outdoors", "a wildlife photograph of a bird"),
    "cat": ("a photo of a {col} cat {bg}", "a cute {col} house cat", "a close up photo of a cat"),
    "deer": ("a photo of a {col} deer {bg}", "a wild deer standing in nature", "a brown deer outdoors"),
    "dog": ("a photo of a {col} dog {bg}", "a cute {col} dog outdoors", "a pet dog portrait"),
    "frog": ("a photo of a {col} frog {bg}", "a green and brown frog", "a close up of a frog"),
    "horse": ("a photo of a {col} horse {bg}", "a {col} horse standing on grass", "a photo of a horse outdoors"),
    "ship": ("a photo of a {col} ship on the ocean", "a boat sailing on blue water", "a large {col} ship at sea"),
    "truck": ("a photo of a {col} truck on the road", "a large {col} semi truck vehicle", "a commercial truck outdoors"),
    "monkey": ("a photo of a monkey in the wild", "a brown monkey portrait", "a wildlife photo of a monkey"),
    "border terrier": (
        "a photo of a cute border terrier dog {bg}",
        "a scruffy brown border terrier puppy",
        "a close up photograph of a border terrier dog",
        "a happy border terrier dog outdoors",
    ),
    "calico cat": (
        "a photo of a cute calico cat {bg}",
        "a tri-color orange black and white calico cat",
        "a close up photograph of a calico cat",
        "a fluffy calico kitten sitting",
    ),
    "flowers": ("a colorful photo of {col} flowers", "blooming garden flowers", "a close up photograph of a flower"),
    "trees": ("a photo of green trees outdoors", "a tall tree in a forest", "nature trees under the sky"),
    "people": ("a photo of a person {bg}", "a human portrait photograph", "people outdoors"),
    "buildings": ("a photo of a building {bg}", "architecture and city buildings", "a large outdoor structure"),
    "nature scenes": ("a scenic photo of a landscape {bg}", "beautiful outdoor nature scenery", "mountains forest and sky"),
    "fruit & veg": ("a photo of fresh fruit and vegetables", "colorful healthy food", "fresh produce on a table"),
    "fish": ("an underwater photo of a {col} fish", "a colorful swimming fish", "marine sea life fish"),
    "insects": ("a close up photo of an insect", "a tiny bug on a plant", "a macro photo of an insect"),
    "world: landscapes & nature": ("a scenic photo of mountains beach and nature", "an outdoor landscape under a sky", "natural scenery photograph"),
    "world: food & drinks": ("a delicious photo of food and drinks", "a plate of tasty meal food", "colorful food photography"),
    "world: safari wildlife": ("a wildlife photo of a wild animal outdoors", "an animal in safari nature", "a nature photo of wildlife"),
    "world: sea life & reptiles": ("a photo of sea life or a reptile", "an underwater creature or lizard", "wildlife reptile marine animal"),
    "world: cats & bears": ("a photo of a big cat lion or bear", "a wild feline or bear portrait", "a furry cat or bear outdoors"),
    "world: dogs": ("a photo of a {col} dog breed {bg}", "a friendly pet dog outdoors", "a close up dog photo"),
    "world: birds": ("a wildlife photo of a bird {bg}", "a bird with feathers outdoors", "a penguin or wild bird"),
    "world: insects & butterflies": ("a macro photo of a colorful butterfly or bug", "an insect with wings", "a butterfly on a plant"),
    "world: everyday objects": ("a photo of an everyday household object", "a close up product photo", "an indoor item on a surface"),
    "world: machines & landmarks": ("a photo of a machine vehicle or landmark", "a city building bridge or vehicle", "man made architecture or vehicle"),
}


def detect_color_and_bg_tags(images_u8: torch.Tensor) -> Tuple[List[str], List[str]]:
    n = images_u8.shape[0]
    h = images_u8.shape[-1]
    c0, c1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    center = images_u8[:, :, c0:c1, c0:c1].float().mean(dim=(2, 3)) / 255.0
    top = images_u8[:, :, : max(1, h // 4), :].float().mean(dim=(2, 3)) / 255.0
    bot = images_u8[:, :, (3 * h) // 4 :, :].float().mean(dim=(2, 3)) / 255.0

    r, g, b = center[:, 0], center[:, 1], center[:, 2]
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    sat = maxc - minc
    lum = (r + g + b) / 3.0

    colors: List[str] = []
    bgs: List[str] = []

    r_np, g_np, b_np = r.numpy(), g.numpy(), b.numpy()
    sat_np, lum_np = sat.numpy(), lum.numpy()
    tr_np, tg_np, tb_np = top[:, 0].numpy(), top[:, 1].numpy(), top[:, 2].numpy()
    br_np, bg_np, bb_np = bot[:, 0].numpy(), bot[:, 1].numpy(), bot[:, 2].numpy()

    for i in range(n):
        if lum_np[i] > 0.78 and sat_np[i] < 0.14:
            col = "white"
        elif lum_np[i] < 0.22 and sat_np[i] < 0.14:
            col = "black"
        elif sat_np[i] < 0.10:
            col = "gray"
        elif r_np[i] > g_np[i] + 0.12 and r_np[i] > b_np[i] + 0.12:
            col = "orange" if g_np[i] > 0.42 else "red"
        elif b_np[i] > r_np[i] + 0.08 and b_np[i] > g_np[i] + 0.04:
            col = "blue"
        elif g_np[i] > r_np[i] + 0.06 and g_np[i] > b_np[i] + 0.06:
            col = "green"
        elif r_np[i] > 0.6 and g_np[i] > 0.55 and b_np[i] < 0.4:
            col = "yellow"
        else:
            col = "brown"
        colors.append(col)

        if tb_np[i] > tr_np[i] + 0.10 and tb_np[i] > 0.50:
            bg = "under a blue sky"
        elif bg_np[i] > br_np[i] + 0.06 and bg_np[i] > bb_np[i] + 0.06:
            bg = "on green grass"
        elif (tr_np[i] + tg_np[i] + tb_np[i]) / 3.0 > 0.85:
            bg = "on a bright white background"
        elif (tr_np[i] + tg_np[i] + tb_np[i]) / 3.0 < 0.18:
            bg = "on a dark background"
        else:
            bg = "outdoors"
        bgs.append(bg)

    return colors, bgs


def load_flickr30k_fast(
    data_dir: Optional[str] = None,
    image_size: int = 32,
    num_shards: int = 4,
) -> Tuple[torch.Tensor, List[List[str]]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    num_shards = max(1, min(9, int(num_shards)))
    cache_path = base_dir / f"flickr30k_64_s{num_shards}.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        images_u8 = blob["images"]
        captions = blob["captions"]
    else:
        import pyarrow.parquet as pq

        all_arrays = []
        all_captions: List[List[str]] = []
        print(f"[LittleDiff-T2I] Downloading Flickr30k human-captioned photos ({num_shards}/9 shards)...", flush=True)
        for s_idx in range(num_shards):
            url = HF_FLICKR30K_SHARD_TEMPLATE.format(idx=s_idx)
            pq_path = base_dir / f"flickr30k_{s_idx:02d}.parquet"
            if not pq_path.exists():
                _download_file(url, pq_path, f"Flickr30k Captioned shard {s_idx + 1}/{num_shards}")
            print(f"[LittleDiff-T2I] Decoding Flickr30k shard {s_idx + 1}/{num_shards}...", flush=True)
            table = pq.read_table(pq_path, columns=["image", "caption"])
            img_col = table["image"].to_pylist()
            cap_col = table["caption"].to_pylist()
            n = len(cap_col)
            arr = np.empty((n, 64, 64, 3), dtype=np.uint8)
            for i, (item, caps) in enumerate(zip(img_col, cap_col)):
                raw_bytes = item["bytes"] if isinstance(item, dict) else item
                arr[i] = _decode_pil_square(raw_bytes, 64)
                clean_caps = [str(c).strip() for c in (caps if isinstance(caps, list) else [caps]) if str(c).strip()]
                all_captions.append(clean_caps if clean_caps else ["a photograph"])
            all_arrays.append(arr)
            try:
                pq_path.unlink(missing_ok=True)
            except OSError:
                pass

        merged = np.concatenate(all_arrays, axis=0)
        images_u8 = torch.from_numpy(merged).permute(0, 3, 1, 2).contiguous()
        tmp = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "captions": all_captions}, tmp)
        os.replace(tmp, cache_path)
        captions = all_captions
        print(f"[LittleDiff-T2I] Cached {len(captions):,} Flickr30k photos ({sum(len(c) for c in captions):,} human captions) at {cache_path}", flush=True)

    return _resize_u8_tensor(images_u8, image_size), captions


def build_enriched_captions_for_megamix(
    images_u8: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
) -> List[List[str]]:
    colors, bgs = detect_color_and_bg_tags(images_u8)
    lbl_np = labels.numpy()
    result: List[List[str]] = []

    for i in range(len(lbl_np)):
        cname = class_names[int(lbl_np[i])]
        col = colors[i]
        bg = bgs[i]
        if cname.startswith("sketch:"):
            subj = cname.replace("sketch:", "").strip()
            result.append(
                [
                    f"a black and white hand-drawn sketch of {subj}",
                    f"a simple pencil drawing of {subj} on white paper",
                    f"a doodle drawing of {subj}",
                ]
            )
        elif cname in CLASS_CAPTION_TEMPLATES:
            tmpls = CLASS_CAPTION_TEMPLATES[cname]
            result.append([t.format(col=col, bg=bg) for t in tmpls])
        else:
            result.append(
                [
                    f"a photo of {col} {cname} {bg}",
                    f"a photograph of {cname}",
                    f"{cname} {bg}",
                ]
            )
    return result


def load_text2img_corpus(
    data_dir: Optional[str] = None,
    image_size: int = 32,
    flickr_shards: int = 4,
    flickr_boost: int = 3,
    include_megamix: bool = True,
) -> Tuple[torch.Tensor, List[List[str]]]:
    fl_imgs, fl_caps = load_flickr30k_fast(data_dir=data_dir, image_size=image_size, num_shards=flickr_shards)

    if not include_megamix:
        return fl_imgs, fl_caps

    mega_imgs, mega_lbls, mega_names = load_mega_mix_fast_tensors(data_dir=data_dir, image_size=image_size)
    mega_caps = build_enriched_captions_for_megamix(mega_imgs, mega_lbls, mega_names)

    fl_boost = max(1, int(flickr_boost))
    imgs_list = [fl_imgs] * fl_boost + [mega_imgs]
    caps_list: List[List[str]] = []
    for _ in range(fl_boost):
        caps_list.extend(fl_caps)
    caps_list.extend(mega_caps)

    all_imgs = torch.cat(imgs_list, dim=0).contiguous()
    total_sents = sum(len(c) for c in caps_list)
    print(
        f"[LittleDiff-T2I] Corpus ready: {all_imgs.shape[0]:,} training slots "
        f"({len(fl_caps):,} Flickr30k x{fl_boost} + {len(mega_caps):,} captioned MegaMix, {total_sents:,} total captions)",
        flush=True,
    )
    return all_imgs, caps_list
