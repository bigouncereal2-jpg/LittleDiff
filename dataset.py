import io
import math
import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

HF_CIFAR10_PARQUET_URL = (
    "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet"
)

HF_STL10_PARQUET_URLS = (
    "https://huggingface.co/datasets/jxie/stl10/resolve/main/data/train-00000-of-00001-d61fb57b85a49f98.parquet",
    "https://huggingface.co/datasets/jxie/stl10/resolve/main/data/test-00000-of-00001-484311d1e8b2e6d7.parquet",
)

CIFAR10_CLASSES = (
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

STL10_CLASSES = (
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
)


def _download_file(url: str, dest: Path, label: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "LittleDiff/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[LittleDiff] Downloading {label}...", flush=True)
    with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = min(100.0, 100.0 * downloaded / total)
                print(f"\r  {label}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="", flush=True)
    print("", flush=True)
    os.replace(tmp, dest)


def load_stl10_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 96,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_96 = base_dir / "stl10_96.pt"

    if cache_96.exists():
        blob = torch.load(cache_96, map_location="cpu", weights_only=True)
        images_u8 = blob["images"]
        labels = blob["labels"]
    else:
        import pyarrow.parquet as pq

        all_arrays = []
        all_labels = []
        for idx, url in enumerate(HF_STL10_PARQUET_URLS):
            pq_path = base_dir / f"stl10_part{idx}.parquet"
            if not pq_path.exists():
                _download_file(url, pq_path, f"STL-10 96px part {idx + 1}/2")
            print(f"[LittleDiff] Decoding STL-10 part {idx + 1}/2...", flush=True)
            table = pq.read_table(pq_path)
            img_col_name = "image" if "image" in table.column_names else "img"
            img_col = table[img_col_name].to_pylist()
            lbl_col = table["label"].to_pylist()
            n = len(lbl_col)
            arr = np.empty((n, 96, 96, 3), dtype=np.uint8)
            for i, item in enumerate(img_col):
                raw_bytes = item["bytes"] if isinstance(item, dict) else item
                pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                if pil.size != (96, 96):
                    pil = pil.resize((96, 96), resample=Image.Resampling.BICUBIC)
                arr[i] = np.asarray(pil, dtype=np.uint8)
            all_arrays.append(arr)
            all_labels.extend(lbl_col)
            try:
                pq_path.unlink(missing_ok=True)
            except OSError:
                pass

        merged = np.concatenate(all_arrays, axis=0)
        images_u8 = torch.from_numpy(merged).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(all_labels, dtype=torch.long)
        tmp_cache = cache_96.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_96)
        print(f"[LittleDiff] Cached {len(labels):,} STL-10 96x96 images at {cache_96}", flush=True)

    if image_size != 96:
        imgs_f = torch.nn.functional.interpolate(
            images_u8.float(),
            size=(image_size, image_size),
            mode="area" if image_size < 96 else "bicubic",
            align_corners=False if image_size > 96 else None,
        )
        images_u8 = imgs_f.clamp(0.0, 255.0).round().to(torch.uint8).contiguous()

    return images_u8, labels, list(STL10_CLASSES)


def load_cifar10_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "cifar10_train.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        parquet_path = base_dir / "cifar10_train.parquet"
        try:
            import pyarrow.parquet as pq

            if not parquet_path.exists():
                _download_file(HF_CIFAR10_PARQUET_URL, parquet_path, "CIFAR-10")

            print("[LittleDiff] Decoding 50,000 CIFAR-10 images into local tensor cache...", flush=True)
            table = pq.read_table(parquet_path, columns=["img", "label"])
            img_col = table["img"].to_pylist()
            label_col = table["label"].to_pylist()
            n = len(label_col)
            arr = np.empty((n, 32, 32, 3), dtype=np.uint8)
            for i, item in enumerate(img_col):
                raw_bytes = item["bytes"] if isinstance(item, dict) else item
                pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                arr[i] = np.asarray(pil, dtype=np.uint8)

            images_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
            labels = torch.tensor(label_col, dtype=torch.long)
            tmp_cache = cache_path.with_suffix(".pt.tmp")
            torch.save({"images": images_u8, "labels": labels}, tmp_cache)
            os.replace(tmp_cache, cache_path)
            try:
                parquet_path.unlink(missing_ok=True)
            except OSError:
                pass
            print(f"[LittleDiff] Cached {n:,} images at {cache_path}", flush=True)
        except Exception as exc:
            print(f"[LittleDiff] Fast mirror unavailable ({exc}); falling back to torchvision CIFAR10.", flush=True)
            ds = datasets.CIFAR10(root=str(base_dir), train=True, download=True)
            images_u8 = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
            labels = torch.tensor(ds.targets, dtype=torch.long)
            torch.save({"images": images_u8, "labels": labels}, cache_path)

    if image_size != 32:
        imgs_f = torch.nn.functional.interpolate(
            images_u8.float(),
            size=(image_size, image_size),
            mode="area" if image_size < 32 else "bicubic",
            align_corners=False if image_size > 32 else None,
        )
        images_u8 = imgs_f.clamp(0.0, 255.0).round().to(torch.uint8).contiguous()

    return images_u8, labels, list(CIFAR10_CLASSES)


HF_CIFAR100_PARQUET_URL = (
    "https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar100/train-00000-of-00001.parquet"
)

HF_QUICKDRAW_SHARD_TEMPLATE = (
    "https://huggingface.co/datasets/oriyonay/quickdraw-mnist/resolve/main/train-{idx:05d}-of-00020.parquet"
)

HF_ANIME_PARQUET_URL = (
    "https://huggingface.co/datasets/puruchinera/anime-faces-256/resolve/main/data/train-00000-of-00004.parquet"
)

HF_WIKIART_PARQUET_URLS = (
    "https://huggingface.co/datasets/huggan/wikiart/resolve/main/data/train-00000-of-00072.parquet",
    "https://huggingface.co/datasets/huggan/wikiart/resolve/main/data/train-00001-of-00072.parquet",
)

HF_TINY_IMAGENET_PARQUET_URL = (
    "https://huggingface.co/datasets/zh-plus/tiny-imagenet/resolve/main/data/train-00000-of-00001-1359597a978bc4fa.parquet"
)

TINY_IMAGENET_GROUPS = (
    "world: sea life & reptiles",
    "world: birds",
    "world: dogs",
    "world: cats & bears",
    "world: insects & butterflies",
    "world: safari wildlife",
    "world: everyday objects",
    "world: machines & landmarks",
    "world: food & drinks",
    "world: landscapes & nature",
)

PET_SPECIAL_CLASSES = (
    "border terrier",
    "calico cat",
)


def _tiny_imagenet_label_to_group(idx: int) -> int:
    if idx <= 17:
        return 0
    if idx <= 20:
        return 1
    if idx <= 26:
        return 2
    if idx <= 32:
        return 3
    if idx <= 40:
        return 4
    if idx <= 53:
        return 5
    if idx <= 112:
        return 6
    if idx <= 166:
        return 7
    if idx <= 185:
        return 8
    return 9

CIFAR100_SUPERCLASSES = (
    "aquatic mammals",
    "fish",
    "flowers",
    "containers",
    "fruit & veg",
    "electronics",
    "furniture",
    "insects",
    "carnivores",
    "buildings",
    "nature scenes",
    "herbivores",
    "medium mammals",
    "invertebrates",
    "people",
    "reptiles",
    "small mammals",
    "trees",
    "vehicles",
    "heavy vehicles",
)

DRAWING_CLASSES = (
    "sketch: eiffel tower",
    "sketch: airplane",
    "sketch: angel",
    "sketch: bed",
    "sketch: chair",
    "sketch: clock",
    "sketch: diamond",
    "sketch: donut",
    "sketch: fork",
    "sketch: frog",
    "sketch: hourglass",
    "sketch: leaf",
    "sketch: line",
    "sketch: mushroom",
    "sketch: octagon",
    "sketch: palm tree",
    "sketch: pants",
    "sketch: pencil",
    "sketch: square",
    "sketch: squiggle",
)


def _resize_u8_tensor(images_u8: torch.Tensor, image_size: int) -> torch.Tensor:
    cur = images_u8.shape[-1]
    if cur == image_size:
        return images_u8
    out_chunks = []
    chunk_sz = 10000
    mode = "area" if image_size < cur else "bicubic"
    align = False if image_size > cur else None
    for start in range(0, images_u8.shape[0], chunk_sz):
        chunk = images_u8[start : start + chunk_sz].float()
        resized = torch.nn.functional.interpolate(chunk, size=(image_size, image_size), mode=mode, align_corners=align)
        out_chunks.append(resized.clamp(0.0, 255.0).round().to(torch.uint8))
    return torch.cat(out_chunks, dim=0).contiguous()


def _decode_pil_square(raw_bytes: bytes, size: int) -> np.ndarray:
    pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    w, h = pil.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        pil = pil.crop((left, top, left + side, top + side))
    if pil.size != (size, size):
        pil = pil.resize((size, size), resample=Image.Resampling.BICUBIC)
    return np.asarray(pil, dtype=np.uint8)


def load_cifar100_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "cifar100_32.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        import pyarrow.parquet as pq

        pq_path = base_dir / "cifar100_train.parquet"
        if not pq_path.exists():
            _download_file(HF_CIFAR100_PARQUET_URL, pq_path, "CIFAR-100 (50k objects/nature/people)")
        print("[LittleDiff] Decoding 50,000 CIFAR-100 images into local tensor cache...", flush=True)
        table = pq.read_table(pq_path, columns=["img", "coarse_label"])
        img_col = table["img"].to_pylist()
        lbl_col = table["coarse_label"].to_pylist()
        n = len(lbl_col)
        arr = np.empty((n, 32, 32, 3), dtype=np.uint8)
        for i, item in enumerate(img_col):
            raw_bytes = item["bytes"] if isinstance(item, dict) else item
            arr[i] = _decode_pil_square(raw_bytes, 32)
        images_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(lbl_col, dtype=torch.long)
        tmp_cache = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_path)
        try:
            pq_path.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"[LittleDiff] Cached {n:,} CIFAR-100 images at {cache_path}", flush=True)

    return _resize_u8_tensor(images_u8, image_size), labels, list(CIFAR100_SUPERCLASSES)


def load_drawings_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 64,
    max_per_class: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "drawings_64.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        import pyarrow.parquet as pq

        all_arrays = []
        all_labels = []
        print("[LittleDiff] Downloading 100,000 QuickDraw hand-drawn sketches (20 shards)...", flush=True)
        for shard_idx in range(20):
            url = HF_QUICKDRAW_SHARD_TEMPLATE.format(idx=shard_idx)
            pq_path = base_dir / f"quickdraw_{shard_idx:02d}.parquet"
            if not pq_path.exists():
                _download_file(url, pq_path, f"QuickDraw Drawings shard {shard_idx + 1}/20")
            table = pq.read_table(pq_path, columns=["image", "label"])
            img_col = table["image"].to_pylist()
            lbl_col = table["label"].to_pylist()
            n = len(lbl_col)
            arr = np.empty((n, 64, 64, 3), dtype=np.uint8)
            for i, item in enumerate(img_col):
                raw_bytes = item["bytes"] if isinstance(item, dict) else item
                arr[i] = _decode_pil_square(raw_bytes, 64)
            all_arrays.append(arr)
            all_labels.extend(lbl_col)
            try:
                pq_path.unlink(missing_ok=True)
            except OSError:
                pass

        merged = np.concatenate(all_arrays, axis=0)
        images_u8 = torch.from_numpy(merged).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(all_labels, dtype=torch.long)
        tmp_cache = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_path)
        print(f"[LittleDiff] Cached {len(labels):,} QuickDraw 64x64 drawings at {cache_path}", flush=True)

    if max_per_class > 0:
        keep_indices = []
        for c in range(len(DRAWING_CLASSES)):
            c_idx = torch.nonzero(labels == c, as_tuple=False).squeeze(1)
            keep_indices.append(c_idx[:max_per_class])
        sel = torch.cat(keep_indices, dim=0)
        images_u8 = images_u8[sel]
        labels = labels[sel]

    return _resize_u8_tensor(images_u8, image_size), labels, list(DRAWING_CLASSES)


def load_anime_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "anime_96.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        import pyarrow.parquet as pq

        pq_path = base_dir / "anime_shard0.parquet"
        if not pq_path.exists():
            _download_file(HF_ANIME_PARQUET_URL, pq_path, "Anime Illustrations")
        print("[LittleDiff] Decoding Anime illustrations into 96x96 cache...", flush=True)
        table = pq.read_table(pq_path)
        img_col_name = "image" if "image" in table.column_names else "img"
        img_col = table[img_col_name].to_pylist()
        n = len(img_col)
        arr = np.empty((n, 96, 96, 3), dtype=np.uint8)
        for i, item in enumerate(img_col):
            raw_bytes = item["bytes"] if isinstance(item, dict) else item
            arr[i] = _decode_pil_square(raw_bytes, 96)
        images_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        labels = torch.zeros(n, dtype=torch.long)
        tmp_cache = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_path)
        try:
            pq_path.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"[LittleDiff] Cached {n:,} Anime illustrations at {cache_path}", flush=True)

    return _resize_u8_tensor(images_u8, image_size), labels, []


def load_paintings_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "paintings_96.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        import pyarrow.parquet as pq

        all_arrays = []
        for idx, url in enumerate(HF_WIKIART_PARQUET_URLS):
            pq_path = base_dir / f"wikiart_part{idx}.parquet"
            if not pq_path.exists():
                _download_file(url, pq_path, f"WikiArt Paintings part {idx + 1}/2")
            print(f"[LittleDiff] Decoding WikiArt Paintings part {idx + 1}/2...", flush=True)
            table = pq.read_table(pq_path, columns=["image"])
            img_col = table["image"].to_pylist()
            n = len(img_col)
            arr = np.empty((n, 96, 96, 3), dtype=np.uint8)
            for i, item in enumerate(img_col):
                raw_bytes = item["bytes"] if isinstance(item, dict) else item
                arr[i] = _decode_pil_square(raw_bytes, 96)
            all_arrays.append(arr)
            try:
                pq_path.unlink(missing_ok=True)
            except OSError:
                pass
        merged = np.concatenate(all_arrays, axis=0)
        images_u8 = torch.from_numpy(merged).permute(0, 3, 1, 2).contiguous()
        labels = torch.zeros(images_u8.shape[0], dtype=torch.long)
        tmp_cache = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_path)
        print(f"[LittleDiff] Cached {images_u8.shape[0]:,} WikiArt paintings at {cache_path}", flush=True)

    return _resize_u8_tensor(images_u8, image_size), labels, []


def load_tiny_imagenet_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "tiny_imagenet_64.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        import pyarrow.parquet as pq

        pq_path = base_dir / "tiny_imagenet_train.parquet"
        if not pq_path.exists():
            _download_file(HF_TINY_IMAGENET_PARQUET_URL, pq_path, "Tiny-ImageNet General Knowledge (100k 64px)")
        print("[LittleDiff] Decoding 100,000 Tiny-ImageNet general-knowledge images into local cache...", flush=True)
        table = pq.read_table(pq_path, columns=["image", "label"])
        img_col = table["image"].to_pylist()
        lbl_col = table["label"].to_pylist()
        n = len(lbl_col)
        arr = np.empty((n, 64, 64, 3), dtype=np.uint8)
        grouped_labels = np.empty((n,), dtype=np.int64)
        for i, (item, raw_lbl) in enumerate(zip(img_col, lbl_col)):
            raw_bytes = item["bytes"] if isinstance(item, dict) else item
            arr[i] = _decode_pil_square(raw_bytes, 64)
            grouped_labels[i] = _tiny_imagenet_label_to_group(int(raw_lbl))
        images_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        labels = torch.from_numpy(grouped_labels)
        tmp_cache = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_path)
        try:
            pq_path.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"[LittleDiff] Cached {n:,} Tiny-ImageNet 64x64 photos at {cache_path}", flush=True)

    return _resize_u8_tensor(images_u8, image_size), labels, list(TINY_IMAGENET_GROUPS)


def _fetch_wikimedia_photos(queries: List[str], target_count: int = 220, size: int = 96) -> List[np.ndarray]:
    import concurrent.futures
    import json
    import urllib.parse

    headers = {"User-Agent": "LittleDiffLocalTrainer/1.0 (https://commons.wikimedia.org; educational)"}
    seen_titles = set()
    thumb_urls: List[str] = []

    for q in queries:
        offset = 0
        while len(thumb_urls) < int(target_count * 1.4) and offset < 500:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrnamespace": "6",
                    "gsrlimit": "50",
                    "gsroffset": str(offset),
                    "prop": "imageinfo",
                    "iiprop": "url|mime",
                    "iiurlwidth": "250",
                    "format": "json",
                }
            )
            api_url = f"https://commons.wikimedia.org/w/api.php?{params}"
            try:
                req = urllib.request.Request(api_url, headers=headers)
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except Exception:
                break

            pages = payload.get("query", {}).get("pages", {})
            if not pages:
                break
            for page in pages.values():
                title = str(page.get("title", ""))
                tl = title.lower()
                if title in seen_titles:
                    continue
                if any(bad in tl for bad in ("map", "diagram", "logo", "icon", "flag", "coat_of_arms", "stamp", "poster", "chart", "svg")):
                    continue
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                mime = str(infos[0].get("mime", ""))
                if not mime.startswith("image/"):
                    continue
                turl = infos[0].get("thumburl") or infos[0].get("url")
                if turl:
                    seen_titles.add(title)
                    thumb_urls.append(turl)
            if "continue" not in payload:
                break
            offset += 50

    def download_one(url: str) -> Optional[np.ndarray]:
        import time

        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read()
                time.sleep(0.12)
                return _decode_pil_square(raw, size)
            except Exception as exc:
                if "429" in str(exc):
                    time.sleep(1.5 * (attempt + 1))
                else:
                    return None
        return None

    results: List[np.ndarray] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for arr in pool.map(download_one, thumb_urls[: int(target_count * 1.4)]):
            if arr is not None:
                results.append(arr)
                if len(results) >= target_count:
                    break
    return results


def load_border_terrier_calico_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 96,
    target_per_class: int = 240,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / "border_terrier_calico_96.pt"

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        images_u8, labels = blob["images"], blob["labels"]
    else:
        print("[LittleDiff] Fetching real Border Terrier photos from Wikimedia Commons...", flush=True)
        bt_list = _fetch_wikimedia_photos(
            ["border terrier", "border terrier dog", "border terriër"],
            target_count=target_per_class,
            size=96,
        )
        print(f"[LittleDiff] Collected {len(bt_list)} Border Terrier photos.", flush=True)

        print("[LittleDiff] Fetching real Calico Cat photos from Wikimedia Commons...", flush=True)
        cal_list = _fetch_wikimedia_photos(
            ["calico cat", "tricolor cat", "tortoiseshell white cat"],
            target_count=target_per_class,
            size=96,
        )
        print(f"[LittleDiff] Collected {len(cal_list)} Calico Cat photos.", flush=True)

        if not bt_list and not cal_list:
            raise RuntimeError("Could not download Border Terrier or Calico Cat photos.")

        arrays = bt_list + cal_list
        lbls = ([0] * len(bt_list)) + ([1] * len(cal_list))
        merged = np.stack(arrays, axis=0)
        images_u8 = torch.from_numpy(merged).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(lbls, dtype=torch.long)
        tmp_cache = cache_path.with_suffix(".pt.tmp")
        torch.save({"images": images_u8, "labels": labels}, tmp_cache)
        os.replace(tmp_cache, cache_path)
        print(f"[LittleDiff] Cached {len(labels):,} Border Terrier + Calico Cat 96x96 photos at {cache_path}", flush=True)

    return _resize_u8_tensor(images_u8, image_size), labels, list(PET_SPECIAL_CLASSES)


def load_mega_mix_fast_tensors(
    data_dir: Optional[str] = None,
    image_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    c10_imgs, c10_lbls, c10_names = load_cifar10_fast_tensors(data_dir=data_dir, image_size=image_size)
    c100_imgs, c100_lbls, c100_names = load_cifar100_fast_tensors(data_dir=data_dir, image_size=image_size)
    drw_imgs, drw_lbls, drw_names = load_drawings_fast_tensors(data_dir=data_dir, image_size=image_size, max_per_class=2500)
    stl_imgs, stl_lbls, stl_names = load_stl10_fast_tensors(data_dir=data_dir, image_size=image_size)
    ti_imgs, ti_lbls, ti_names = load_tiny_imagenet_fast_tensors(data_dir=data_dir, image_size=image_size)
    pet_imgs, pet_lbls, pet_names = load_border_terrier_calico_fast_tensors(data_dir=data_dir, image_size=image_size)

    combined_names = list(c10_names) + ["monkey"] + list(c100_names) + list(ti_names) + list(drw_names) + list(pet_names)
    stl_to_combined = {
        "airplane": 0,
        "car": 1,
        "bird": 2,
        "cat": 3,
        "deer": 4,
        "dog": 5,
        "horse": 7,
        "ship": 8,
        "truck": 9,
        "monkey": 10,
    }
    stl_remap = torch.tensor([stl_to_combined[name] for name in stl_names], dtype=torch.long)
    stl_lbls_mapped = stl_remap[stl_lbls]

    c100_offset = len(c10_names) + 1
    ti_offset = c100_offset + len(c100_names)
    drw_offset = ti_offset + len(ti_names)
    pet_offset = drw_offset + len(drw_names)

    pet_boost = 10
    pet_imgs_boosted = pet_imgs.repeat(pet_boost, 1, 1, 1)
    pet_lbls_boosted = (pet_lbls + pet_offset).repeat(pet_boost)

    all_imgs = torch.cat([c10_imgs, stl_imgs, c100_imgs, ti_imgs, drw_imgs, pet_imgs_boosted], dim=0).contiguous()
    all_lbls = torch.cat(
        [c10_lbls, stl_lbls_mapped, c100_lbls + c100_offset, ti_lbls + ti_offset, drw_lbls + drw_offset, pet_lbls_boosted],
        dim=0,
    ).contiguous()
    print(
        f"[LittleDiff] Mega Mix ready: {len(all_lbls):,} images across {len(combined_names)} classes "
        f"(Photos + Tiny-ImageNet General Knowledge + Drawings + Extra Border Terriers & Calico Cats)",
        flush=True,
    )
    return all_imgs, all_lbls, combined_names


def load_fast_dataset_tensors(
    dataset_name: str,
    data_dir: Optional[str] = None,
    image_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    name = dataset_name.lower()
    if name == "cifar10":
        return load_cifar10_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "cifar100":
        return load_cifar100_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "stl10":
        return load_stl10_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "tiny_imagenet":
        return load_tiny_imagenet_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "pets_special":
        return load_border_terrier_calico_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "drawings":
        return load_drawings_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "anime":
        return load_anime_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "paintings":
        return load_paintings_fast_tensors(data_dir=data_dir, image_size=image_size)
    if name == "mega_mix":
        return load_mega_mix_fast_tensors(data_dir=data_dir, image_size=image_size)
    raise ValueError(f"Unknown built-in dataset: {dataset_name}")


class FlatImageDataset(Dataset):
    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.files = sorted(
            p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.files:
            raise ValueError(f"No image files found under {root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.files[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, 0


def build_transforms(image_size: int, is_cifar: bool = False) -> transforms.Compose:
    ops = []
    if not is_cifar or image_size != 32:
        ops.append(transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC))
        ops.append(transforms.CenterCrop(image_size))
    ops.extend(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(ops)


def load_training_dataset(
    dataset_name: str = "cifar10",
    data_dir: Optional[str] = None,
    image_size: int = 32,
) -> Tuple[Dataset, List[str]]:
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent / "data")

    if dataset_name.lower() == "cifar10":
        base_dir.mkdir(parents=True, exist_ok=True)
        tfm = build_transforms(image_size=image_size, is_cifar=True)
        ds = datasets.CIFAR10(root=str(base_dir), train=True, download=True, transform=tfm)
        return ds, list(CIFAR10_CLASSES)

    if dataset_name.lower() == "custom":
        if not data_dir or not os.path.isdir(data_dir):
            raise ValueError(f"Custom dataset directory does not exist: {data_dir}")
        tfm = build_transforms(image_size=image_size, is_cifar=False)
        root_path = Path(data_dir)
        subdirs = [d for d in sorted(root_path.iterdir()) if d.is_dir()]
        has_class_subdirs = False
        for d in subdirs:
            if any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in d.iterdir()):
                has_class_subdirs = True
                break
        if has_class_subdirs:
            ds = datasets.ImageFolder(root=str(root_path), transform=tfm)
            return ds, list(ds.classes)
        ds = FlatImageDataset(root=str(root_path), transform=tfm)
        return ds, []

    raise ValueError(f"Unsupported dataset: {dataset_name}. Use 'cifar10' or 'custom'.")


def tensor_to_pil_list(images: torch.Tensor, scale: int = 1, resample: str = "nearest") -> List[Image.Image]:
    imgs = ((images.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    imgs = imgs.permute(0, 2, 3, 1).numpy()
    mode = Image.Resampling.NEAREST if resample == "nearest" else Image.Resampling.LANCZOS
    result = []
    for arr in imgs:
        pil = Image.fromarray(arr, mode="RGB")
        if scale > 1:
            pil = pil.resize((pil.width * scale, pil.height * scale), resample=mode)
        result.append(pil)
    return result


def make_image_grid(
    images: torch.Tensor,
    nrow: Optional[int] = None,
    padding: int = 2,
    pad_value: int = 20,
    scale: int = 1,
    resample: str = "nearest",
) -> Image.Image:
    pil_list = tensor_to_pil_list(images, scale=scale, resample=resample)
    n = len(pil_list)
    if n == 0:
        raise ValueError("Cannot make grid of empty tensor")
    if nrow is None:
        nrow = int(math.ceil(math.sqrt(n)))
    ncol = int(math.ceil(n / nrow))

    w, h = pil_list[0].size
    grid_w = nrow * w + (nrow + 1) * padding
    grid_h = ncol * h + (ncol + 1) * padding
    canvas = Image.new("RGB", (grid_w, grid_h), color=(pad_value, pad_value, pad_value))

    for idx, img in enumerate(pil_list):
        r = idx // nrow
        c = idx % nrow
        x = padding + c * (w + padding)
        y = padding + r * (h + padding)
        canvas.paste(img, (x, y))
    return canvas


def pil_to_tensor(img: Image.Image, image_size: int) -> torch.Tensor:
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor
