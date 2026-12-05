import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from dataset import (
    CIFAR10_CLASSES,
    DRAWING_CLASSES,
    _decode_pil_square,
    _download_file,
    _resize_u8_tensor,
    load_border_terrier_calico_fast_tensors,
    load_cifar10_fast_tensors,
    load_drawings_fast_tensors,
)
from text_dataset import detect_color_and_bg_tags, load_flickr30k_fast

HF_TINY_IMAGENET_PARQUET = "https://huggingface.co/api/datasets/zh-plus/tiny-imagenet/parquet/default/train"
HF_TINY_IMAGENET_INFO = "https://huggingface.co/datasets/zh-plus/tiny-imagenet/resolve/main/dataset_infos.json"
IMAGENET_WORDS_URL = "https://raw.githubusercontent.com/seshuad/IMagenet/master/tiny-imagenet-200/words.txt"

HF_CIFAR100_PARQUET = "https://huggingface.co/api/datasets/uoft-cs/cifar100/parquet/cifar100/train"
HF_CIFAR100_INFO = "https://datasets-server.huggingface.co/info?dataset=uoft-cs/cifar100"

HF_FOOD101_VAL_PARQUET = "https://huggingface.co/api/datasets/ethz/food101/parquet/default/validation"
HF_FOOD101_INFO = "https://datasets-server.huggingface.co/info?dataset=ethz/food101"


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "LittleDiff/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def _clean_label_name(name: str) -> str:
    clean = name.replace("_", " ").strip().lower()
    aliases = {
        "automobile": "car",
        "aquarium fish": "fish",
        "cup cakes": "cupcake",
        "donuts": "donut",
        "french fries": "french fries",
        "hot dog": "hot dog",
        "ice cream": "ice cream",
        "labrador retriever": "labrador retriever",
        "persian cat": "persian cat",
        "egyptian cat": "egyptian cat",
        "african elephant": "elephant",
        "pickup truck": "pickup truck",
        "police van": "police car",
        "sports car": "sports car",
    }
    return aliases.get(clean, clean)


def load_tiny_imagenet_fine200(
    data_dir: Optional[str] = None,
    image_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "tiny_imagenet_fine200_64.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return _resize_u8_tensor(blob["images"], image_size), blob["labels"].long(), list(blob["class_names"])

    import pyarrow.parquet as pq

    print("[LittleDiff-Vision] Downloading Tiny-ImageNet (200 exact object classes)...", flush=True)
    info = _fetch_json(HF_TINY_IMAGENET_INFO)
    wnids = info[list(info.keys())[0]]["features"]["label"]["names"]

    req = urllib.request.Request(IMAGENET_WORDS_URL, headers={"User-Agent": "LittleDiff/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        lines = r.read().decode("utf-8", errors="ignore").splitlines()
    wmap: Dict[str, str] = {}
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) >= 2:
            wmap[parts[0].strip()] = _clean_label_name(parts[1].split(",")[0])
    class_names = [wmap.get(w, w) for w in wnids]

    urls = _fetch_json(HF_TINY_IMAGENET_PARQUET)
    all_imgs = []
    all_lbls = []
    for idx, url in enumerate(urls):
        pq_path = base_dir / f"tiny200_tmp_{idx}.parquet"
        if not pq_path.exists():
            _download_file(url, pq_path, f"Tiny-ImageNet 200-class shard {idx + 1}/{len(urls)}")
        table = pq.read_table(pq_path, columns=["image", "label"])
        img_col = table["image"].to_pylist()
        lbl_col = table["label"].to_pylist()
        n = len(lbl_col)
        arr = np.empty((n, 64, 64, 3), dtype=np.uint8)
        for i, item in enumerate(img_col):
            raw = item["bytes"] if isinstance(item, dict) else item
            arr[i] = _decode_pil_square(raw, 64)
        all_imgs.append(arr)
        all_lbls.append(np.asarray(lbl_col, dtype=np.int64))
        try:
            pq_path.unlink(missing_ok=True)
        except OSError:
            pass

    imgs_u8 = torch.from_numpy(np.concatenate(all_imgs, axis=0)).permute(0, 3, 1, 2).contiguous()
    lbls_t = torch.from_numpy(np.concatenate(all_lbls, axis=0)).long()
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save({"images": imgs_u8, "labels": lbls_t, "class_names": class_names}, tmp)
    os.replace(tmp, cache_path)
    print(f"[LittleDiff-Vision] Cached Tiny-ImageNet 200-class ({imgs_u8.shape[0]:,} photos) at {cache_path}", flush=True)
    return _resize_u8_tensor(imgs_u8, image_size), lbls_t, class_names


def load_cifar100_fine100(
    data_dir: Optional[str] = None,
    image_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "cifar100_fine100_32.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return _resize_u8_tensor(blob["images"], image_size), blob["labels"].long(), list(blob["class_names"])

    import pyarrow.parquet as pq

    print("[LittleDiff-Vision] Downloading CIFAR-100 (100 exact object classes)...", flush=True)
    info = _fetch_json(HF_CIFAR100_INFO)["dataset_info"]
    raw_names = info[list(info.keys())[0]]["features"]["fine_label"]["names"]
    class_names = [_clean_label_name(n) for n in raw_names]

    urls = _fetch_json(HF_CIFAR100_PARQUET)
    all_imgs = []
    all_lbls = []
    for idx, url in enumerate(urls):
        pq_path = base_dir / f"cifar100_fine_tmp_{idx}.parquet"
        if not pq_path.exists():
            _download_file(url, pq_path, f"CIFAR-100 100-class shard {idx + 1}/{len(urls)}")
        table = pq.read_table(pq_path, columns=["img", "fine_label"])
        img_col = table["img"].to_pylist()
        lbl_col = table["fine_label"].to_pylist()
        n = len(lbl_col)
        arr = np.empty((n, 32, 32, 3), dtype=np.uint8)
        for i, item in enumerate(img_col):
            raw = item["bytes"] if isinstance(item, dict) else item
            arr[i] = _decode_pil_square(raw, 32)
        all_imgs.append(arr)
        all_lbls.append(np.asarray(lbl_col, dtype=np.int64))
        try:
            pq_path.unlink(missing_ok=True)
        except OSError:
            pass

    imgs_u8 = torch.from_numpy(np.concatenate(all_imgs, axis=0)).permute(0, 3, 1, 2).contiguous()
    lbls_t = torch.from_numpy(np.concatenate(all_lbls, axis=0)).long()
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save({"images": imgs_u8, "labels": lbls_t, "class_names": class_names}, tmp)
    os.replace(tmp, cache_path)
    print(f"[LittleDiff-Vision] Cached CIFAR-100 100-class ({imgs_u8.shape[0]:,} images) at {cache_path}", flush=True)
    return _resize_u8_tensor(imgs_u8, image_size), lbls_t, class_names


def load_food101_fast(
    data_dir: Optional[str] = None,
    image_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "food101_64.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return _resize_u8_tensor(blob["images"], image_size), blob["labels"].long(), list(blob["class_names"])

    import pyarrow.parquet as pq

    print("[LittleDiff-Vision] Downloading Food-101 (101 real food classes: hamburger, pizza, fries, sushi, donuts...)...", flush=True)
    info = _fetch_json(HF_FOOD101_INFO)["dataset_info"]
    raw_names = info[list(info.keys())[0]]["features"]["label"]["names"]
    class_names = [_clean_label_name(n) for n in raw_names]

    urls = _fetch_json(HF_FOOD101_VAL_PARQUET)
    all_imgs = []
    all_lbls = []
    for idx, url in enumerate(urls):
        pq_path = base_dir / f"food101_tmp_{idx}.parquet"
        if not pq_path.exists():
            _download_file(url, pq_path, f"Food-101 shard {idx + 1}/{len(urls)}")
        table = pq.read_table(pq_path, columns=["image", "label"])
        img_col = table["image"].to_pylist()
        lbl_col = table["label"].to_pylist()
        n = len(lbl_col)
        arr = np.empty((n, 64, 64, 3), dtype=np.uint8)
        for i, item in enumerate(img_col):
            raw = item["bytes"] if isinstance(item, dict) else item
            arr[i] = _decode_pil_square(raw, 64)
        all_imgs.append(arr)
        all_lbls.append(np.asarray(lbl_col, dtype=np.int64))
        try:
            pq_path.unlink(missing_ok=True)
        except OSError:
            pass

    imgs_u8 = torch.from_numpy(np.concatenate(all_imgs, axis=0)).permute(0, 3, 1, 2).contiguous()
    lbls_t = torch.from_numpy(np.concatenate(all_lbls, axis=0)).long()
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save({"images": imgs_u8, "labels": lbls_t, "class_names": class_names}, tmp)
    os.replace(tmp, cache_path)
    print(f"[LittleDiff-Vision] Cached Food-101 ({imgs_u8.shape[0]:,} food photos across 101 foods) at {cache_path}", flush=True)
    return _resize_u8_tensor(imgs_u8, image_size), lbls_t, class_names


def _article(word: str) -> str:
    w = word.strip().lower()
    if not w:
        return "a"
    return "an" if w[0] in "aeiou" else "a"


def build_specific_captions(
    images_u8: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    is_food_set: set,
) -> List[List[str]]:
    colors, bgs = detect_color_and_bg_tags(images_u8)
    lbl_np = labels.numpy()
    out: List[List[str]] = []
    for i in range(len(lbl_np)):
        cname = class_names[int(lbl_np[i])]
        col = colors[i]
        bg = bgs[i]
        if cname.startswith("sketch:"):
            subj = cname.replace("sketch:", "").strip()
            art = _article(subj)
            out.append(
                [
                    f"a black and white sketch of {art} {subj}",
                    f"a hand drawn pencil drawing of {art} {subj}",
                    f"a simple doodle sketch of {art} {subj}",
                ]
            )
        elif cname in is_food_set:
            art = _article(cname)
            out.append(
                [
                    f"a close up photo of {art} {cname}",
                    f"a delicious photo of {cname} food",
                    f"a photograph of {art} {cname} on a plate",
                ]
            )
        elif cname == "border terrier":
            out.append(
                [
                    f"a photo of a cute border terrier dog {bg}",
                    "a close up photograph of a brown border terrier dog",
                    "a scruffy border terrier puppy",
                ]
            )
        elif cname == "calico cat":
            out.append(
                [
                    f"a photo of a cute tri-color calico cat {bg}",
                    "a close up photograph of an orange black and white calico cat",
                    "a fluffy calico cat sitting",
                ]
            )
        else:
            art = _article(cname)
            art_col = _article(col)
            out.append(
                [
                    f"a photo of {art} {cname} {bg}",
                    f"a close up photograph of {art_col} {col} {cname}",
                    f"a photograph of {art} {cname}",
                ]
            )
    return out


def load_fine_vision_corpus(
    data_dir: Optional[str] = None,
    image_size: int = 64,
    flickr_shards: int = 4,
    flickr_boost: int = 5,
) -> Tuple[torch.Tensor, List[List[str]], torch.Tensor, torch.Tensor, List[str]]:
    tiny_imgs, tiny_lbls, tiny_names = load_tiny_imagenet_fine200(data_dir=data_dir, image_size=image_size)
    c100_imgs, c100_lbls, c100_names = load_cifar100_fine100(data_dir=data_dir, image_size=image_size)
    food_imgs, food_lbls, food_names = load_food101_fast(data_dir=data_dir, image_size=image_size)
    c10_imgs, c10_lbls, _ = load_cifar10_fast_tensors(data_dir=data_dir, image_size=image_size)
    c10_names = [_clean_label_name(c) for c in CIFAR10_CLASSES]

    pets_imgs, pets_lbls, pets_names = load_border_terrier_calico_fast_tensors(data_dir=data_dir, image_size=image_size)
    pets_names = [_clean_label_name(c) for c in pets_names]

    draw_imgs_all, draw_lbls_all, _ = load_drawings_fast_tensors(data_dir=data_dir, image_size=image_size)
    draw_names = [f"sketch: {c}" for c in DRAWING_CLASSES]
    keep_draw_idx = []
    for cid in range(len(draw_names)):
        matches = (draw_lbls_all == cid).nonzero(as_tuple=False).squeeze(1)
        keep_draw_idx.append(matches[:2000])
    keep_draw = torch.cat(keep_draw_idx, dim=0)
    draw_imgs = draw_imgs_all[keep_draw]
    draw_lbls = draw_lbls_all[keep_draw]

    unified_names: List[str] = []
    name_to_id: Dict[str, int] = {}

    def register_names(names_list: List[str]) -> torch.Tensor:
        remap = []
        for nm in names_list:
            if nm not in name_to_id:
                name_to_id[nm] = len(unified_names)
                unified_names.append(nm)
            remap.append(name_to_id[nm])
        return torch.tensor(remap, dtype=torch.long)

    tiny_mapped = register_names(tiny_names)[tiny_lbls]
    c100_mapped = register_names(c100_names)[c100_lbls]
    food_mapped = register_names(food_names)[food_lbls]
    c10_mapped = register_names(c10_names)[c10_lbls]
    pets_mapped = register_names(pets_names)[pets_lbls]
    draw_mapped = register_names(draw_names)[draw_lbls]

    food_set = set(food_names) | {"pizza", "espresso", "guacamole", "ice cream", "pretzel", "banana", "lemon", "orange", "apple", "pear", "meat loaf", "mashed potato", "pomegranate", "ice lolly"}

    labeled_imgs = torch.cat(
        [tiny_imgs, c100_imgs, food_imgs, food_imgs, c10_imgs, draw_imgs] + [pets_imgs] * 12,
        dim=0,
    ).contiguous()
    labeled_cls = torch.cat(
        [tiny_mapped, c100_mapped, food_mapped, food_mapped, c10_mapped, draw_mapped] + [pets_mapped] * 12,
        dim=0,
    ).contiguous()

    n_sketch = draw_imgs.shape[0]
    n_pets_rep = pets_imgs.shape[0] * 12
    n_photo_pre = labeled_imgs.shape[0] - n_sketch - n_pets_rep
    labeled_style = torch.cat(
        [
            torch.zeros(n_photo_pre, dtype=torch.long),
            torch.ones(n_sketch, dtype=torch.long),
            torch.zeros(n_pets_rep, dtype=torch.long),
        ],
        dim=0,
    )

    labeled_caps = build_specific_captions(labeled_imgs, labeled_cls, unified_names, food_set)

    fl_imgs, fl_caps = load_flickr30k_fast(data_dir=data_dir, image_size=image_size, num_shards=flickr_shards)
    fl_b = max(1, int(flickr_boost))
    n_fl = fl_imgs.shape[0]
    fl_cls = torch.full((n_fl,), -100, dtype=torch.long)
    fl_style = torch.zeros((n_fl,), dtype=torch.long)

    all_imgs = torch.cat([fl_imgs] * fl_b + [labeled_imgs], dim=0).contiguous()
    all_cls = torch.cat([fl_cls] * fl_b + [labeled_cls], dim=0).contiguous()
    all_style = torch.cat([fl_style] * fl_b + [labeled_style], dim=0).contiguous()

    all_caps: List[List[str]] = []
    for _ in range(fl_b):
        all_caps.extend(fl_caps)
    all_caps.extend(labeled_caps)

    print(
        f"[LittleDiff-Vision v2] Fine-Grained Corpus ready: {all_imgs.shape[0]:,} slots | "
        f"{len(unified_names)} exact classes (Tiny-ImageNet-200 + CIFAR-100 + Food-101 + Pets + 20 Sketches + Flickr30k x{fl_b})",
        flush=True,
    )
    return all_imgs, all_caps, all_cls, all_style, unified_names
