import argparse
import base64
import gc
import io
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

from dataset import make_image_grid, pil_to_tensor, tensor_to_pil_list
from generate import resolve_class_id
from model import FlowUNet, ModelConfig, RectifiedFlow, load_checkpoint
from text_model import SimpleTextTokenizer, TextFlowUNet, TextModelConfig, TextRectifiedFlow, load_text_checkpoint
from upscaler import DEFAULT_UPSCALER_PATH, SuperResNet2x, apply_target_resolution, load_upscaler
from vision_model import LittleVisionNet, load_vision_checkpoint

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
DEFAULT_VISION_PATH = CHECKPOINT_DIR / "vision_describer_64px.pt"
SAMPLES_DIR = ROOT_DIR / "outputs" / "samples"
GENERATED_DIR = ROOT_DIR / "outputs" / "generated"
LOG_PATH = ROOT_DIR / "outputs" / "training_log.json"


def pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def pils_to_b64_gif(frames: List[Image.Image], duration_ms: int = 105) -> str:
    buf = io.BytesIO()
    loop_seq = frames + list(reversed(frames[1:-1])) if len(frames) > 2 else frames
    loop_seq[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=loop_seq[1:],
        duration=duration_ms,
        loop=0,
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_mask_tensor(mask_b64: str, image_size: int) -> torch.Tensor:
    if "," in mask_b64:
        mask_b64 = mask_b64.split(",", 1)[1]
    raw = base64.b64decode(mask_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    img = img.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    alpha = arr[:, :, 3] / 255.0
    rgb_max = arr[:, :, :3].max(axis=2) / 255.0
    mask = np.where(alpha > 0.05, np.maximum(alpha, rgb_max), 0.0)
    mask = (mask > 0.15).astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)


def parse_prompt_to_classes(prompt: str, class_names: Tuple[str, ...]) -> Tuple[Optional[int], Optional[int], float]:
    if not prompt or not class_names:
        return None, None, 0.0
    text = prompt.lower()
    alias_map = {
        "car": "automobile",
        "auto": "automobile",
        "sedan": "automobile",
        "coupe": "automobile",
        "vehicle": "automobile",
        "plane": "airplane",
        "jet": "airplane",
        "aircraft": "airplane",
        "fighter": "airplane",
        "boat": "ship",
        "vessel": "ship",
        "yacht": "ship",
        "sail": "ship",
        "puppy": "dog",
        "hound": "dog",
        "kitten": "cat",
        "feline": "cat",
        "pony": "horse",
        "stallion": "horse",
        "toad": "frog",
        "lorry": "truck",
        "semi": "truck",
        "pickup": "truck",
        "stag": "deer",
        "buck": "deer",
        "eagle": "bird",
        "owl": "bird",
        "parrot": "bird",
        "terrier": "border terrier",
        "border": "border terrier",
        "calico": "calico cat",
        "tortie": "calico cat",
        "pizza": "world: food & drinks",
        "burger": "world: food & drinks",
        "coffee": "world: food & drinks",
        "beach": "world: landscapes & nature",
        "mountain": "world: landscapes & nature",
        "ocean": "world: landscapes & nature",
        "elephant": "world: safari wildlife",
        "lion": "world: cats & bears",
        "bear": "world: cats & bears",
        "butterfly": "world: insects & butterflies",
    }
    lower_names = [c.lower() for c in class_names]
    candidates: List[Tuple[str, int]] = [(cname, idx) for idx, cname in enumerate(lower_names)]
    for alias, target in alias_map.items():
        if target in lower_names:
            candidates.append((alias, lower_names.index(target)))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)

    occupied = [False] * len(text)
    found: List[Tuple[int, int]] = []
    for phrase, idx in candidates:
        pos = text.find(phrase)
        if pos == -1:
            continue
        end = pos + len(phrase)
        if any(occupied[pos:end]):
            continue
        if all(existing_idx != idx for _, existing_idx in found):
            found.append((pos, idx))
            for k in range(pos, end):
                occupied[k] = True
    found.sort(key=lambda item: item[0])
    if not found:
        return None, None, 0.0
    if len(found) == 1:
        return found[0][1], None, 0.0
    return found[0][1], found[1][1], 0.5


class StudioEngine:
    def __init__(self, checkpoint_path: Path, force_cpu: bool = False):
        self.checkpoint_path = checkpoint_path
        self.preferred_device = torch.device("cuda" if (torch.cuda.is_available() and not force_cpu) else "cpu")
        self.device = self.preferred_device
        self.device_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self.lock = threading.Lock()
        self.flow = RectifiedFlow()
        self.text_flow = TextRectifiedFlow()
        self.model = None
        self.tokenizer: Optional[SimpleTextTokenizer] = None
        self.is_text_model: bool = False
        self.ckpt_meta: dict = {}
        self.ckpt_mtime: float = 0.0
        self.last_load_error: Optional[str] = None
        self.upscaler: Optional[SuperResNet2x] = None
        self.upscaler_mtime: float = 0.0
        self.vision_model: Optional[LittleVisionNet] = None
        self.vision_tokenizer: Optional[SimpleTextTokenizer] = None
        self.vision_meta: dict = {}
        self.vision_mtime: float = 0.0
        self.vision_device: torch.device = self.device
        self.train_proc: Optional[subprocess.Popen] = None
        self.train_lines: List[str] = []
        self.reload_if_needed(force=True)
        self.reload_vision_if_needed()

    def list_checkpoints(self) -> List[str]:
        if not CHECKPOINT_DIR.exists():
            return []
        files = [
            p for p in CHECKPOINT_DIR.glob("*.pt")
            if not p.name.startswith("upscaler") and not p.name.startswith("vision_")
        ]
        files.sort(key=lambda p: (p.name != "latest.pt", p.name))
        return [p.name for p in files]

    def switch_checkpoint(self, filename: str) -> dict:
        clean_name = Path(filename).name
        target = CHECKPOINT_DIR / clean_name
        if not target.exists():
            return {"ok": False, "error": f"Checkpoint not found: {clean_name}"}
        prev_path = self.checkpoint_path
        prev_mtime = self.ckpt_mtime
        self.checkpoint_path = target
        self.ckpt_mtime = 0.0
        ok = self.reload_if_needed(force=True)
        if not ok:
            self.checkpoint_path = prev_path
            self.ckpt_mtime = prev_mtime
            return {
                "ok": False,
                "checkpoint": prev_path.name,
                "error": self.last_load_error or f"Failed to load {clean_name}",
                "meta": self.ckpt_meta,
            }
        return {"ok": True, "checkpoint": clean_name, "meta": self.ckpt_meta}

    def reload_upscaler_if_needed(self) -> None:
        if not DEFAULT_UPSCALER_PATH.exists():
            return
        mtime = DEFAULT_UPSCALER_PATH.stat().st_mtime
        if self.upscaler is not None and mtime <= self.upscaler_mtime:
            return
        try:
            self.upscaler = load_upscaler(DEFAULT_UPSCALER_PATH, device=self.device)
            self.upscaler_mtime = mtime
        except Exception:
            try:
                self.upscaler = load_upscaler(DEFAULT_UPSCALER_PATH, device=torch.device("cpu"))
                self.upscaler_mtime = mtime
            except Exception:
                pass

    def _find_vision_checkpoint(self) -> Optional[Path]:
        if DEFAULT_VISION_PATH.exists():
            return DEFAULT_VISION_PATH
        if CHECKPOINT_DIR.exists():
            cands = sorted(CHECKPOINT_DIR.glob("vision_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                return cands[0]
        return None

    def reload_vision_if_needed(self) -> None:
        vpath = self._find_vision_checkpoint()
        if vpath is None:
            return
        try:
            mtime = vpath.stat().st_mtime
        except OSError:
            return
        if self.vision_model is not None and mtime <= self.vision_mtime:
            return
        try:
            dev = self.preferred_device
            try:
                vmodel, vtok, vckpt = load_vision_checkpoint(str(vpath), device=dev)
                self.vision_device = dev
            except RuntimeError:
                vmodel, vtok, vckpt = load_vision_checkpoint(str(vpath), device=torch.device("cpu"))
                self.vision_device = torch.device("cpu")
            self.vision_model = vmodel
            self.vision_tokenizer = vtok
            self.vision_meta = {
                "checkpoint": vpath.name,
                "epoch": int(vckpt.get("epoch", 0)),
                "params": vmodel.count_parameters(),
                "num_classes": vmodel.config.num_classes,
                "vocab_size": vtok.vocab_size,
                "image_size": vmodel.config.image_size,
            }
            self.vision_mtime = mtime
        except Exception:
            pass

    def describe_image(self, req: dict) -> dict:
        self.reload_vision_if_needed()
        if self.vision_model is None or self.vision_tokenizer is None:
            return {
                "ok": False,
                "error": "Vision Reader AI is not trained yet. Click 'Train Vision AI' below or run train_vision.bat first.",
            }
        img_b64 = str(req.get("image_b64", "")).strip()
        if not img_b64:
            return {"ok": False, "error": "Please upload or select an image first."}
        if "," in img_b64:
            img_b64 = img_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(img_b64)
        pil_img = Image.open(io.BytesIO(raw_bytes))

        custom_raw = str(req.get("custom_labels", "")).strip()
        custom_labels = [c.strip() for c in custom_raw.split(",") if c.strip()] if custom_raw else None
        beam_size = max(1, min(6, int(req.get("beam_size", 4))))

        with self.lock:
            t0 = time.time()
            result = self.vision_model.inspect_image(
                pil_img=pil_img,
                tokenizer=self.vision_tokenizer,
                device=self.vision_device,
                custom_labels=custom_labels,
                beam_size=beam_size,
            )
            elapsed_ms = round((time.time() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "elapsed_ms": elapsed_ms,
            "vision_meta": self.vision_meta,
            **result,
        }

    @staticmethod
    def _load_ckpt_cpu_with_retry(path: Path, retries: int = 8, delay_s: float = 0.25) -> dict:
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                return torch.load(str(path), map_location="cpu", weights_only=False)
            except (PermissionError, OSError, EOFError, RuntimeError) as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    time.sleep(delay_s)
        assert last_exc is not None
        raise last_exc

    def reload_if_needed(self, force: bool = False) -> bool:
        if not self.checkpoint_path.exists():
            self.reload_upscaler_if_needed()
            return False
        try:
            mtime = self.checkpoint_path.stat().st_mtime
        except OSError:
            return False
        if not force and self.model is not None and mtime <= self.ckpt_mtime:
            self.reload_upscaler_if_needed()
            return False
        with self.lock:
            try:
                ckpt = self._load_ckpt_cpu_with_retry(self.checkpoint_path)
                is_t2i = (ckpt.get("arch") == "text_flow_unet") or ("tokenizer" in ckpt)

                if is_t2i:
                    cfg = TextModelConfig.from_dict(ckpt["config"])
                    tokenizer = SimpleTextTokenizer.from_dict(ckpt["tokenizer"])
                    new_model = TextFlowUNet(cfg)
                    state_dict = ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt["model_state_dict"]
                    new_model.load_state_dict(state_dict)
                else:
                    cfg = ModelConfig.from_dict(ckpt["config"])
                    tokenizer = None
                    new_model = FlowUNet(cfg)
                    state_dict = ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt["model_state_dict"]
                    new_model.load_state_dict(state_dict)
                new_model.eval()

                epoch_val = int(ckpt.get("epoch", 0))
                step_val = int(ckpt.get("global_step", 0))
                best_loss_val = ckpt.get("best_loss")
                del state_dict
                del ckpt

                prev_model = self.model
                self.model = None
                del prev_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                target_device = self.preferred_device
                try:
                    new_model = new_model.to(target_device)
                    self.device = target_device
                    self.device_name = torch.cuda.get_device_name(0) if target_device.type == "cuda" else "CPU"
                except RuntimeError as dev_exc:
                    if target_device.type == "cuda" and "out of memory" in str(dev_exc).lower():
                        gc.collect()
                        torch.cuda.empty_cache()
                        new_model = new_model.to("cpu")
                        self.device = torch.device("cpu")
                        self.device_name = "CPU (GPU busy)"
                    else:
                        raise

                self.model = new_model
                self.tokenizer = tokenizer
                self.is_text_model = is_t2i
                self.ckpt_meta = {
                    "arch": "text_flow_unet" if self.is_text_model else "class_flow_unet",
                    "is_text_model": self.is_text_model,
                    "epoch": epoch_val,
                    "global_step": step_val,
                    "best_loss": best_loss_val,
                    "params": new_model.count_parameters(),
                    "vocab_size": self.tokenizer.vocab_size if self.tokenizer is not None else 0,
                    "config": new_model.config.to_dict(),
                }
                self.ckpt_mtime = mtime
                self.last_load_error = None
                if self.upscaler is not None:
                    try:
                        self.upscaler = self.upscaler.to(self.device)
                    except Exception:
                        self.upscaler = None
                        self.upscaler_mtime = 0.0
                self.reload_upscaler_if_needed()
                return True
            except Exception as exc:
                self.last_load_error = f"{type(exc).__name__}: {exc}"
                print(f"[LittleDiff] Failed to load {self.checkpoint_path.name}: {self.last_load_error}", flush=True)
                return False

    def get_status(self) -> dict:
        self.reload_if_needed(force=False)
        self.reload_vision_if_needed()
        log_data = None
        if LOG_PATH.exists():
            try:
                with open(LOG_PATH, "r", encoding="utf-8") as f:
                    log_data = json.load(f)
            except Exception:
                log_data = None

        samples = []
        if SAMPLES_DIR.exists():
            for p in sorted(SAMPLES_DIR.glob("*epoch_*.png")):
                samples.append(p.name)

        train_running = self.train_proc is not None and self.train_proc.poll() is None
        return {
            "model_loaded": self.model is not None,
            "upscaler_loaded": self.upscaler is not None,
            "vision_loaded": self.vision_model is not None,
            "vision_meta": self.vision_meta,
            "checkpoint": self.checkpoint_path.name,
            "checkpoints": self.list_checkpoints(),
            "device": self.device_name,
            "last_load_error": self.last_load_error,
            "meta": self.ckpt_meta,
            "training_log": log_data,
            "training_process_active": train_running,
            "training_stdout": self.train_lines[-45:],
            "sample_files": samples,
        }

    def start_training(
        self,
        add_epochs: int = 20,
        max_minutes: float = 0.0,
        batch_size: int = 128,
        lr: float = 3e-4,
        custom_dir: str = "",
        preset: str = "cifar10_32",
        model_size: str = "base",
    ) -> dict:
        if self.train_proc is not None and self.train_proc.poll() is None:
            return {"ok": False, "error": "Training is already running."}

        size = model_size.lower()
        if size not in ("base", "medium", "large", "xl", "ultra"):
            size = "base"

        size_bs_map = {"base": 128, "medium": 128, "large": 128, "xl": 96, "ultra": 64}
        size_accum_map = {"base": 1, "medium": 1, "large": 1, "xl": 1, "ultra": 2}
        size_lr_map = {"base": 3e-4, "medium": 2.5e-4, "large": 2e-4, "xl": 1.8e-4, "ultra": 1.5e-4}

        if not custom_dir.strip() and preset.startswith("vision_"):
            vis_size = size if size in ("base", "medium", "large") else "medium"
            save_name = "vision_describer_64px.pt" if vis_size == "medium" else f"vision_describer_{vis_size}_64px.pt"
            cmd = [
                sys.executable,
                str(ROOT_DIR / "train_vision.py"),
                "--image_size", "64",
                "--model_size", vis_size,
                "--save_name", save_name,
                "--batch_size", "128" if vis_size != "large" else "96",
                "--resume", "latest",
            ]
            if max_minutes > 0:
                cmd.extend(["--max_minutes", str(float(max_minutes))])
            else:
                cmd.extend(["--add_epochs", str(max(1, int(add_epochs)))])
            self.train_lines = [f"$ {' '.join(cmd)}"]
            self.train_proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            def vision_reader(proc: subprocess.Popen) -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.train_lines.append(line.rstrip())
                    if len(self.train_lines) > 250:
                        self.train_lines = self.train_lines[-250:]
                proc.wait()
                self.train_lines.append(f"[Process exited with code {proc.returncode}]")
                self.reload_vision_if_needed()

            threading.Thread(target=vision_reader, args=(self.train_proc,), daemon=True).start()
            return {"ok": True, "message": "Vision Image Reader AI training started."}

        if not custom_dir.strip() and preset.startswith("text2img_"):
            t2i_size = size if size in ("base", "medium", "large") else "large"
            sz = 64 if "64" in preset else 32
            t2i_bs = 128 if sz == 32 else (48 if t2i_size == "base" else 32)
            t2i_accum = 1 if sz == 32 else 2
            save_name = f"text2img_{t2i_size}_{sz}px.pt"
            cmd = [
                sys.executable,
                str(ROOT_DIR / "train_text2img.py"),
                "--image_size", str(sz),
                "--model_size", t2i_size,
                "--save_name", save_name,
                "--batch_size", str(t2i_bs),
                "--grad_accum", str(t2i_accum),
                "--resume", "latest",
            ]
            if max_minutes > 0:
                cmd.extend(["--max_minutes", str(float(max_minutes))])
            else:
                cmd.extend(["--add_epochs", str(max(1, int(add_epochs)))])
            self.train_lines = [f"$ {' '.join(cmd)}"]
            self.train_proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            def t2i_reader(proc: subprocess.Popen) -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.train_lines.append(line.rstrip())
                    if len(self.train_lines) > 250:
                        self.train_lines = self.train_lines[-250:]
                proc.wait()
                self.train_lines.append(f"[Process exited with code {proc.returncode}]")
                self.reload_if_needed(force=True)

            threading.Thread(target=t2i_reader, args=(self.train_proc,), daemon=True).start()
            return {"ok": True, "message": "Free-Text T2I training started."}

        cmd = [sys.executable, str(ROOT_DIR / "train.py"), "--model_size", size]
        eff_bs = size_bs_map[size]
        eff_accum = size_accum_map[size]
        eff_lr = size_lr_map[size]

        if custom_dir.strip():
            sz = 64 if "64" in preset else (96 if "96" in preset else (16 if "16" in preset else 32))
            save_name = f"custom_{size}_{sz}px.pt" if size != "base" else f"custom_{sz}px.pt"
            cmd.extend(
                [
                    "--dataset", "custom",
                    "--data_dir", custom_dir.strip(),
                    "--image_size", str(sz),
                    "--save_name", save_name,
                    "--resume", "latest",
                ]
            )
            if sz >= 64:
                eff_bs = min(eff_bs, 32 if size in ("large", "xl", "ultra") else 48)
                eff_accum = max(eff_accum, 2)
        else:
            preset_table = {
                "cifar10_32":      ("cifar10",       32, "latest.pt" if size == "base" else f"model_{size}_32px.pt"),
                "cifar10_16":      ("cifar10",       16, "lowres_16px.pt" if size == "base" else f"lowres_{size}_16px.pt"),
                "mega_mix_32":     ("mega_mix",      32, f"megamix_{size}_32px.pt"),
                "mega_mix_64":     ("mega_mix",      64, f"megamix_{size}_64px.pt"),
                "tiny_imagenet_64":("tiny_imagenet", 64, f"world_{size}_64px.pt"),
                "pets_special_64": ("pets_special",  64, f"pets_bt_calico_{size}_64px.pt"),
                "drawings_32":     ("drawings",      32, f"drawings_{size}_32px.pt"),
                "drawings_64":     ("drawings",      64, f"drawings_{size}_64px.pt"),
                "cifar100_32":     ("cifar100",      32, f"cifar100_{size}_32px.pt"),
                "anime_64":        ("anime",         64, f"anime_{size}_64px.pt"),
                "paintings_64":    ("paintings",     64, f"paintings_{size}_64px.pt"),
                "stl10_64":        ("stl10",         64, "highres_64px.pt" if size == "base" else f"highres_{size}_64px.pt"),
                "stl10_96":        ("stl10",         96, "highres_96px.pt" if size == "base" else f"highres_{size}_96px.pt"),
            }
            ds_name, sz, save_name = preset_table.get(preset, preset_table["cifar10_32"])
            cmd.extend(["--dataset", ds_name, "--image_size", str(sz), "--save_name", save_name, "--resume", "latest"])
            if sz <= 16:
                eff_bs = min(256, eff_bs * 2)
            elif sz == 64:
                eff_bs = min(eff_bs, 24 if size in ("xl", "ultra") else 32)
                eff_accum = max(eff_accum, 2)
            elif sz >= 96:
                eff_bs = min(eff_bs, 16)
                eff_accum = max(eff_accum, 3)

        if max_minutes > 0:
            cmd.extend(["--max_minutes", str(float(max_minutes))])
        else:
            cmd.extend(["--add_epochs", str(max(1, int(add_epochs)))])

        cmd.extend(
            [
                "--batch_size", str(eff_bs),
                "--grad_accum", str(eff_accum),
                "--lr", str(eff_lr),
                "--ema_decay", "0.9995",
                "--save_every", "1",
            ]
        )

        self.train_lines = [f"$ {' '.join(cmd)}"]
        self.train_proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def reader(proc: subprocess.Popen) -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.train_lines.append(line.rstrip())
                if len(self.train_lines) > 250:
                    self.train_lines = self.train_lines[-250:]
            proc.wait()
            self.train_lines.append(f"[Process exited with code {proc.returncode}]")
            self.reload_if_needed(force=True)

        threading.Thread(target=reader, args=(self.train_proc,), daemon=True).start()
        return {"ok": True, "message": "Training started."}

    def stop_training(self) -> dict:
        if self.train_proc is None or self.train_proc.poll() is not None:
            return {"ok": False, "error": "No studio-managed training process is running."}
        self.train_proc.terminate()
        self.train_lines.append("[Stop requested]")
        return {"ok": True, "message": "Stop signal sent."}

    def generate(self, req: dict, emit_event: Optional[Callable[[dict], None]] = None) -> dict:
        self.reload_if_needed(force=False)
        if self.model is None:
            raise RuntimeError("No trained checkpoint found yet. Wait for epoch 1 or start training.")

        with self.lock:
            model = self.model
            cfg = model.config

            if self.is_text_model and self.tokenizer is not None:
                prompt = str(req.get("prompt", "")).strip() or "a photo of a cute border terrier dog on green grass"
                neg_prompt = str(req.get("neg_prompt", "")).strip()
                count = max(1, min(16, int(req.get("count", 4))))
                steps = max(4, min(80, int(req.get("steps", 32))))
                cfg_scale = max(1.0, min(12.0, float(req.get("cfg", 4.5))))
                use_interval = bool(req.get("cfg_interval", True))
                cfg_interval = (0.05, 0.95) if use_interval else (0.0, 1.0)
                time_shift = max(0.4, min(3.0, float(req.get("time_shift", 1.0))))
                solver = str(req.get("solver", "heun")).lower()
                if solver not in ("euler", "heun", "midpoint"):
                    solver = "heun"
                resample = str(req.get("resample", "nearest")).lower()
                if resample not in ("nearest", "lanczos"):
                    resample = "nearest"
                seed_raw = req.get("seed")
                seed = random.randint(0, 2_147_483_647) if (seed_raw is None or str(seed_raw).strip() == "") else int(seed_raw)
                variation_base_seed = req.get("variation_base_seed")
                variation_index = int(req.get("variation_index", 0))
                variation_strength = max(0.05, min(0.95, float(req.get("variation_strength", 0.35))))
                variation_base_seed = int(variation_base_seed) if (variation_base_seed is not None and str(variation_base_seed).strip() != "") else None

                init_tensor = None
                strength = float(req.get("strength", 1.0))
                init_b64 = req.get("init_image_b64")
                if init_b64:
                    if "," in init_b64:
                        init_b64 = init_b64.split(",", 1)[1]
                    init_tensor = pil_to_tensor(Image.open(io.BytesIO(base64.b64decode(init_b64))), cfg.image_size)
                mask_tensor = None
                mask_b64 = req.get("mask_image_b64")
                if mask_b64 and init_tensor is not None:
                    mask_tensor = b64_to_mask_tensor(mask_b64, cfg.image_size)

                live_mode = str(req.get("live_mode", "xt")).lower()
                if live_mode not in ("xt", "x1"):
                    live_mode = "xt"
                live_delay_ms = max(0, min(200, int(req.get("live_delay_ms", 0) or 0)))
                req_res = int(req.get("resolution", 0) or 0)
                target_res = req_res if req_res > 0 else cfg.image_size
                short_lbl = prompt if len(prompt) <= 26 else (prompt[:23] + "...")

                if emit_event is not None:
                    emit_event(
                        {
                            "type": "start",
                            "seed": seed,
                            "count": count,
                            "steps": steps,
                            "resolution": target_res,
                            "labels": [short_lbl] * count,
                            "resolved_label": prompt,
                        }
                    )

                def on_t2i_step(step_idx: int, total_steps: int, t_val: float, vis_tensor: torch.Tensor) -> None:
                    if emit_event is None:
                        return
                    step_pils = tensor_to_pil_list(vis_tensor, scale=1, resample="nearest")
                    emit_event(
                        {
                            "type": "step",
                            "step": step_idx,
                            "steps": total_steps,
                            "t": round(float(t_val), 3),
                            "images": ["data:image/png;base64," + pil_to_b64_png(p) for p in step_pils],
                        }
                    )
                    if live_delay_ms > 0 and step_idx < total_steps:
                        time.sleep(live_delay_ms / 1000.0)

                t0 = time.time()
                samples, frames = self.text_flow.sample(
                    model=model,
                    tokenizer=self.tokenizer,
                    prompts=[prompt] * count,
                    device=self.device,
                    negative_prompt=neg_prompt,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    cfg_interval=cfg_interval,
                    time_shift=time_shift,
                    solver=solver,
                    seed=seed,
                    variation_base_seed=variation_base_seed,
                    variation_index=variation_index,
                    variation_strength=variation_strength,
                    init_image=init_tensor,
                    strength=strength,
                    inpaint_mask=mask_tensor,
                    capture_frames=8 if mask_tensor is None else 0,
                    step_callback=on_t2i_step if emit_event is not None else None,
                    live_preview_mode=live_mode,
                )
                elapsed = time.time() - t0
                resolved_samples = apply_target_resolution(samples, target_res, self.upscaler, self.device)
                used_sr = (target_res > cfg.image_size) and (self.upscaler is not None)
                disp_scale = 8 if target_res <= 16 else (6 if target_res <= 32 else (3 if target_res <= 64 else (2 if target_res <= 128 else 1)))
                display_pils = tensor_to_pil_list(resolved_samples, scale=disp_scale, resample=resample)
                export_pils = tensor_to_pil_list(resolved_samples, scale=1, resample="nearest")
                native_pils = tensor_to_pil_list(samples, scale=1, resample="nearest")
                images_out = [
                    {
                        "index": idx,
                        "label": short_lbl,
                        "data_url": "data:image/png;base64," + pil_to_b64_png(d_img),
                        "export_url": "data:image/png;base64," + pil_to_b64_png(e_img),
                        "native_url": "data:image/png;base64," + pil_to_b64_png(n_img),
                    }
                    for idx, (d_img, e_img, n_img) in enumerate(zip(display_pils, export_pils, native_pils))
                ]
                filmstrip_out = []
                for t_val, f_tensor in frames:
                    f_res = apply_target_resolution(f_tensor[:1], min(target_res, 64), self.upscaler, self.device)
                    f_scale = 4 if f_res.shape[-1] <= 32 else 2
                    filmstrip_out.append(
                        {
                            "t": round(float(t_val), 2),
                            "data_url": "data:image/png;base64," + pil_to_b64_png(tensor_to_pil_list(f_res, scale=f_scale, resample=resample)[0]),
                        }
                    )
                grid_pil = make_image_grid(resolved_samples, padding=4, pad_value=18, scale=1 if target_res >= 64 else disp_scale, resample=resample)
                saved_path = None
                if req.get("save_to_disk"):
                    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
                    saved_path = str(GENERATED_DIR / f"t2i_{target_res}px_{seed}_{time.strftime('%Y%m%d_%H%M%S')}.png")
                    grid_pil.save(saved_path)
                res_tag = f"{target_res}x{target_res}" + (" AI-SR" if used_sr else (" Low-Res" if target_res < cfg.image_size else " Native"))
                return {
                    "ok": True,
                    "seed": seed,
                    "resolution": target_res,
                    "res_tag": res_tag,
                    "elapsed_ms": round(elapsed * 1000.0, 1),
                    "epoch": self.ckpt_meta.get("epoch", 0),
                    "resolved_label": prompt + (f" [neg: {neg_prompt}]" if neg_prompt else ""),
                    "images": images_out,
                    "grid_url": "data:image/png;base64," + pil_to_b64_png(grid_pil),
                    "filmstrip": filmstrip_out,
                    "saved_path": saved_path,
                }

            class_names = cfg.class_names

            prompt = str(req.get("prompt", "")).strip()
            class_mode = str(req.get("class_name", "all")).strip()
            blend_class = str(req.get("blend_class", "")).strip()
            blend_alpha = float(req.get("blend_alpha", 0.0))
            neg_class = str(req.get("neg_class", "")).strip()
            neg_scale = max(0.0, min(5.0, float(req.get("neg_scale", 0.0))))
            count = max(1, min(16, int(req.get("count", 4))))
            steps = max(4, min(80, int(req.get("steps", 32))))
            cfg_scale = max(1.0, min(10.0, float(req.get("cfg", 3.2))))
            use_interval = bool(req.get("cfg_interval", True))
            cfg_interval = (0.08, 0.94) if use_interval else (0.0, 1.0)
            time_shift = max(0.4, min(3.0, float(req.get("time_shift", 1.0))))
            solver = str(req.get("solver", "heun")).lower()
            if solver not in ("euler", "heun", "midpoint"):
                solver = "heun"
            scale = max(1, min(10, int(req.get("scale", 6))))
            resample = str(req.get("resample", "nearest")).lower()
            if resample not in ("nearest", "lanczos"):
                resample = "nearest"

            seed_raw = req.get("seed")
            if seed_raw is None or str(seed_raw).strip() == "":
                seed = random.randint(0, 2_147_483_647)
            else:
                seed = int(seed_raw)

            variation_base_seed = req.get("variation_base_seed")
            variation_index = int(req.get("variation_index", 0))
            variation_strength = max(0.05, min(0.95, float(req.get("variation_strength", 0.35))))
            if variation_base_seed is not None and str(variation_base_seed).strip() != "":
                variation_base_seed = int(variation_base_seed)
            else:
                variation_base_seed = None

            init_tensor = None
            strength = float(req.get("strength", 1.0))
            init_b64 = req.get("init_image_b64")
            if init_b64:
                if "," in init_b64:
                    init_b64 = init_b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(init_b64)
                init_pil = Image.open(io.BytesIO(raw_bytes))
                init_tensor = pil_to_tensor(init_pil, cfg.image_size)

            mask_tensor = None
            mask_b64 = req.get("mask_image_b64")
            if mask_b64 and init_tensor is not None:
                mask_tensor = b64_to_mask_tensor(mask_b64, cfg.image_size)

            class_ids = None
            class_weights = None
            neg_cid = None
            resolved_label = "unconditional"

            if cfg.num_classes > 0:
                if neg_class:
                    neg_cid = resolve_class_id(neg_class, class_names)
                if prompt:
                    p1, p2, p_alpha = parse_prompt_to_classes(prompt, class_names)
                    if p1 is not None and p2 is not None:
                        w = torch.zeros(cfg.num_classes + 1, dtype=torch.float32)
                        w[p1] = 1.0 - p_alpha
                        w[p2] = p_alpha
                        class_weights = w
                        resolved_label = f"{class_names[p1]} + {class_names[p2]} (50/50)"
                    elif p1 is not None:
                        class_ids = p1
                        resolved_label = class_names[p1]
                    else:
                        class_ids = None
                        resolved_label = f"unconditional ('{prompt}')"
                elif blend_class and blend_alpha > 0.0 and class_mode.lower() not in ("all", "random", "uncond"):
                    id_a = resolve_class_id(class_mode, class_names)
                    id_b = resolve_class_id(blend_class, class_names)
                    if id_a is not None and id_b is not None:
                        a = max(0.0, min(1.0, blend_alpha))
                        w = torch.zeros(cfg.num_classes + 1, dtype=torch.float32)
                        w[id_a] = 1.0 - a
                        w[id_b] = a
                        class_weights = w
                        resolved_label = f"{class_names[id_a]} ({int((1 - a) * 100)}%) + {class_names[id_b]} ({int(a * 100)}%)"
                elif class_mode.lower() == "all":
                    class_ids = [c % cfg.num_classes for c in range(count)]
                    resolved_label = "all classes"
                elif class_mode.lower() == "random":
                    rng = random.Random(seed)
                    class_ids = [rng.randrange(cfg.num_classes) for _ in range(count)]
                    resolved_label = "random classes"
                elif class_mode.lower() in ("uncond", "unconditional", "none"):
                    class_ids = None
                    resolved_label = "unconditional"
                else:
                    cid = resolve_class_id(class_mode, class_names)
                    class_ids = cid
                    resolved_label = class_names[cid] if cid is not None else "unconditional"

            live_mode = str(req.get("live_mode", "xt")).lower()
            if live_mode not in ("xt", "x1"):
                live_mode = "xt"
            live_delay_ms = max(0, min(200, int(req.get("live_delay_ms", 0) or 0)))

            req_res = int(req.get("resolution", 0) or 0)
            target_res = req_res if req_res > 0 else cfg.image_size

            per_card_labels = [
                class_names[class_ids[idx]] if isinstance(class_ids, list) else resolved_label
                for idx in range(count)
            ]

            if emit_event is not None:
                emit_event(
                    {
                        "type": "start",
                        "seed": seed,
                        "count": count,
                        "steps": steps,
                        "resolution": target_res,
                        "labels": per_card_labels,
                        "resolved_label": resolved_label,
                    }
                )

            def on_step(step_idx: int, total_steps: int, t_val: float, vis_tensor: torch.Tensor) -> None:
                if emit_event is None:
                    return
                step_pils = tensor_to_pil_list(vis_tensor, scale=1, resample="nearest")
                emit_event(
                    {
                        "type": "step",
                        "step": step_idx,
                        "steps": total_steps,
                        "t": round(float(t_val), 3),
                        "images": ["data:image/png;base64," + pil_to_b64_png(p) for p in step_pils],
                    }
                )
                if live_delay_ms > 0 and step_idx < total_steps:
                    time.sleep(live_delay_ms / 1000.0)

            t0 = time.time()
            samples, frames = self.flow.sample(
                model=model,
                num_samples=count,
                device=self.device,
                class_ids=class_ids,
                class_weights=class_weights,
                neg_class_ids=neg_cid,
                neg_scale=neg_scale if neg_cid is not None else 0.0,
                steps=steps,
                cfg_scale=cfg_scale if (class_ids is not None or class_weights is not None) else 1.0,
                cfg_interval=cfg_interval,
                time_shift=time_shift,
                solver=solver,
                seed=seed,
                variation_base_seed=variation_base_seed,
                variation_index=variation_index,
                variation_strength=variation_strength,
                init_image=init_tensor,
                strength=strength,
                inpaint_mask=mask_tensor,
                capture_frames=8 if mask_tensor is None else 0,
                step_callback=on_step if emit_event is not None else None,
                live_preview_mode=live_mode,
            )
            elapsed = time.time() - t0

            resolved_samples = apply_target_resolution(samples, target_res, self.upscaler, self.device)
            used_sr = (target_res > cfg.image_size) and (self.upscaler is not None)

            if target_res <= 16:
                disp_scale = 8
            elif target_res <= 32:
                disp_scale = 6
            elif target_res <= 64:
                disp_scale = 3
            elif target_res <= 128:
                disp_scale = 2
            else:
                disp_scale = 1

            display_pils = tensor_to_pil_list(resolved_samples, scale=disp_scale, resample=resample)
            export_pils = tensor_to_pil_list(resolved_samples, scale=1, resample="nearest")
            native_pils = tensor_to_pil_list(samples, scale=1, resample="nearest")

            images_out = []
            for idx, (disp_img, exp_img, nat_img) in enumerate(zip(display_pils, export_pils, native_pils)):
                if isinstance(class_ids, list):
                    lbl = class_names[class_ids[idx]]
                else:
                    lbl = resolved_label
                images_out.append(
                    {
                        "index": idx,
                        "label": lbl,
                        "data_url": "data:image/png;base64," + pil_to_b64_png(disp_img),
                        "export_url": "data:image/png;base64," + pil_to_b64_png(exp_img),
                        "native_url": "data:image/png;base64," + pil_to_b64_png(nat_img),
                    }
                )

            filmstrip_out = []
            for t_val, f_tensor in frames:
                f_res = apply_target_resolution(f_tensor[:1], min(target_res, 64), self.upscaler, self.device)
                f_scale = 4 if f_res.shape[-1] <= 32 else 2
                frame_pil = tensor_to_pil_list(f_res, scale=f_scale, resample=resample)[0]
                filmstrip_out.append(
                    {
                        "t": round(float(t_val), 2),
                        "data_url": "data:image/png;base64," + pil_to_b64_png(frame_pil),
                    }
                )

            grid_pil = make_image_grid(resolved_samples, padding=4, pad_value=18, scale=1 if target_res >= 64 else disp_scale, resample=resample)
            saved_path = None
            if req.get("save_to_disk"):
                GENERATED_DIR.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                fname = f"studio_{target_res}px_{seed}_{stamp}.png"
                saved_path = str(GENERATED_DIR / fname)
                grid_pil.save(saved_path)

            res_tag = f"{target_res}x{target_res}" + (" AI-SR" if used_sr else (" Low-Res" if target_res < cfg.image_size else " Native"))
            return {
                "ok": True,
                "seed": seed,
                "resolution": target_res,
                "res_tag": res_tag,
                "elapsed_ms": round(elapsed * 1000.0, 1),
                "epoch": self.ckpt_meta.get("epoch", 0),
                "resolved_label": resolved_label + (f" (avoid {neg_class})" if (neg_cid is not None and neg_scale > 0) else ""),
                "images": images_out,
                "grid_url": "data:image/png;base64," + pil_to_b64_png(grid_pil),
                "filmstrip": filmstrip_out,
                "saved_path": saved_path,
            }

    def generate_morph(self, req: dict) -> dict:
        self.reload_if_needed(force=False)
        if self.model is None:
            raise RuntimeError("No trained checkpoint found yet.")

        with self.lock:
            model = self.model
            if self.is_text_model and self.tokenizer is not None:
                prompt_a = str(req.get("prompt_a") or req.get("class_a") or "a photo of a cute border terrier dog on green grass")
                prompt_b = str(req.get("prompt_b") or req.get("class_b") or "a photo of a tri-color calico cat sitting")
                seed_a_raw = req.get("seed_a")
                seed_b_raw = req.get("seed_b")
                seed_a = int(seed_a_raw) if (seed_a_raw is not None and str(seed_a_raw).strip() != "") else random.randint(0, 999999)
                seed_b = int(seed_b_raw) if (seed_b_raw is not None and str(seed_b_raw).strip() != "") else random.randint(0, 999999)
                num_frames = max(4, min(20, int(req.get("frames", 12))))
                steps = max(8, min(64, int(req.get("steps", 32))))
                cfg_scale = max(1.0, min(10.0, float(req.get("cfg", 4.5))))
                solver = str(req.get("solver", "heun")).lower()
                resample = str(req.get("resample", "nearest")).lower()
                req_res = int(req.get("resolution", 0) or 0)
                target_res = req_res if req_res > 0 else model.config.image_size

                t0 = time.time()
                samples = self.text_flow.sample_morph(
                    model=model,
                    tokenizer=self.tokenizer,
                    device=self.device,
                    prompt_a=prompt_a,
                    prompt_b=prompt_b,
                    seed_a=seed_a,
                    seed_b=seed_b,
                    num_frames=num_frames,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    solver=solver,
                )
                samples = apply_target_resolution(samples, target_res, self.upscaler, self.device)
                elapsed = time.time() - t0
                gif_scale = 8 if target_res <= 16 else (6 if target_res <= 32 else (3 if target_res <= 64 else (2 if target_res <= 128 else 1)))
                pils = tensor_to_pil_list(samples, scale=gif_scale, resample=resample)
                return {
                    "ok": True,
                    "seed_a": seed_a,
                    "seed_b": seed_b,
                    "resolution": target_res,
                    "class_a": prompt_a[:28],
                    "class_b": prompt_b[:28],
                    "elapsed_ms": round(elapsed * 1000.0, 1),
                    "gif_url": "data:image/gif;base64," + pils_to_b64_gif(pils, duration_ms=105),
                    "frames": ["data:image/png;base64," + pil_to_b64_png(p) for p in pils],
                }

            class_names = model.config.class_names
            class_a_name = str(req.get("class_a", "airplane"))
            class_b_name = str(req.get("class_b", "ship"))
            cid_a = resolve_class_id(class_a_name, class_names) if model.config.num_classes > 0 else None
            cid_b = resolve_class_id(class_b_name, class_names) if model.config.num_classes > 0 else None

            seed_a_raw = req.get("seed_a")
            seed_b_raw = req.get("seed_b")
            seed_a = int(seed_a_raw) if (seed_a_raw is not None and str(seed_a_raw).strip() != "") else random.randint(0, 999999)
            seed_b = int(seed_b_raw) if (seed_b_raw is not None and str(seed_b_raw).strip() != "") else random.randint(0, 999999)

            num_frames = max(4, min(20, int(req.get("frames", 12))))
            steps = max(8, min(64, int(req.get("steps", 32))))
            cfg_scale = max(1.0, min(8.0, float(req.get("cfg", 3.2))))
            solver = str(req.get("solver", "heun")).lower()
            resample = str(req.get("resample", "nearest")).lower()
            req_res = int(req.get("resolution", 0) or 0)
            target_res = req_res if req_res > 0 else model.config.image_size

            t0 = time.time()
            samples = self.flow.sample_morph(
                model=model,
                device=self.device,
                class_a=cid_a,
                class_b=cid_b,
                seed_a=seed_a,
                seed_b=seed_b,
                num_frames=num_frames,
                steps=steps,
                cfg_scale=cfg_scale,
                solver=solver,
            )
            samples = apply_target_resolution(samples, target_res, self.upscaler, self.device)
            elapsed = time.time() - t0

            gif_scale = 8 if target_res <= 16 else (6 if target_res <= 32 else (3 if target_res <= 64 else (2 if target_res <= 128 else 1)))
            pils = tensor_to_pil_list(samples, scale=gif_scale, resample=resample)
            gif_b64 = pils_to_b64_gif(pils, duration_ms=105)
            frame_urls = ["data:image/png;base64," + pil_to_b64_png(p) for p in pils]

            return {
                "ok": True,
                "seed_a": seed_a,
                "seed_b": seed_b,
                "resolution": target_res,
                "class_a": class_names[cid_a] if cid_a is not None else "uncond",
                "class_b": class_names[cid_b] if cid_b is not None else "uncond",
                "elapsed_ms": round(elapsed * 1000.0, 1),
                "gif_url": "data:image/gif;base64," + gif_b64,
                "frames": frame_urls,
            }


UI_HTML_PATH = ROOT_DIR / "studio_ui.html"


def load_ui_html() -> bytes:
    return UI_HTML_PATH.read_bytes()


def make_handler(engine: StudioEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = load_ui_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/status":
                qs = parse_qs(parsed.query)
                if qs.get("reload", ["0"])[0] == "1":
                    engine.reload_if_needed(force=True)
                self.send_json(engine.get_status())
                return

            if path.startswith("/samples/"):
                fname = Path(path[len("/samples/"):]).name
                target = SAMPLES_DIR / fname
                if target.exists() and target.is_file():
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(404)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self.send_json({"ok": False, "error": "Invalid JSON body."}, status=400)
                return

            if parsed.path == "/api/generate":
                try:
                    self.send_json(engine.generate(body))
                except Exception as exc:
                    self.send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if parsed.path == "/api/generate_stream":
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(ev: dict) -> None:
                    line = (json.dumps(ev) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                try:
                    result = engine.generate(body, emit_event=emit)
                    emit({"type": "done", **result})
                except Exception as exc:
                    try:
                        emit({"type": "error", "error": str(exc)})
                    except Exception:
                        pass
                return

            if parsed.path == "/api/morph":
                try:
                    self.send_json(engine.generate_morph(body))
                except Exception as exc:
                    self.send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if parsed.path == "/api/vision/describe":
                try:
                    self.send_json(engine.describe_image(body))
                except Exception as exc:
                    self.send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if parsed.path == "/api/checkpoint":
                self.send_json(engine.switch_checkpoint(str(body.get("checkpoint", ""))))
                return

            if parsed.path == "/api/train/start":
                out = engine.start_training(
                    add_epochs=int(body.get("add_epochs", 20)),
                    max_minutes=float(body.get("max_minutes", 0.0)),
                    batch_size=int(body.get("batch_size", 128)),
                    custom_dir=str(body.get("custom_dir", "")),
                    preset=str(body.get("preset", "cifar10_32")),
                    model_size=str(body.get("model_size", "base")),
                )
                self.send_json(out)
                return

            if parsed.path == "/api/train/stop":
                self.send_json(engine.stop_training())
                return

            self.send_error(404)

    return Handler


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        super().server_bind()


def pick_default_checkpoint() -> Path:
    if CHECKPOINT_DIR.exists():
        candidates = [
            p for p in CHECKPOINT_DIR.glob("*.pt")
            if not p.name.startswith("upscaler") and not p.name.startswith("vision_")
        ]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]
    return CHECKPOINT_DIR / "latest.pt"


def bind_studio_server(host: str, preferred_port: int, handler_cls) -> Tuple[ExclusiveThreadingHTTPServer, int]:
    last_err: Optional[OSError] = None
    for port in range(preferred_port, preferred_port + 20):
        try:
            srv = ExclusiveThreadingHTTPServer((host, port), handler_cls)
            return srv, port
        except OSError as exc:
            last_err = exc
            if port == preferred_port:
                print(
                    f"[LittleDiff] Port {preferred_port} is already used by another Studio window; trying next free port...",
                    flush=True,
                )
    assert last_err is not None
    raise last_err


def main() -> None:
    p = argparse.ArgumentParser(description="Launch LittleDiff Optical Studio web interface.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--checkpoint", type=str, default=str(pick_default_checkpoint()))
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    engine = StudioEngine(Path(args.checkpoint), force_cpu=args.cpu)
    server, actual_port = bind_studio_server(args.host, args.port, make_handler(engine))
    url = f"http://{args.host}:{actual_port}"

    print("=" * 60)
    print(f"LittleDiff Optical Studio running at {url}")
    print(f"Device: {engine.device_name}")
    if engine.model is not None:
        print(
            f"Loaded {engine.checkpoint_path.name} | epoch {engine.ckpt_meta['epoch']} "
            f"({engine.ckpt_meta['params'] / 1e6:.2f}M params)"
        )
    else:
        print("No checkpoint loaded yet. Studio will auto-load once training saves one.")
    print("Press Ctrl+C to stop.")
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LittleDiff] Studio stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
