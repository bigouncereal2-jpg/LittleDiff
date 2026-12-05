import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image

from dataset import make_image_grid, pil_to_tensor, tensor_to_pil_list
from model import RectifiedFlow, load_checkpoint
from upscaler import apply_target_resolution, load_upscaler

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT_DIR / "checkpoints" / "latest.pt"
GENERATED_DIR = ROOT_DIR / "outputs" / "generated"


def resolve_class_id(class_arg: str, class_names: Tuple[str, ...]) -> Optional[int]:
    if not class_names:
        return None
    val = class_arg.strip().lower()
    if val in ("", "none", "uncond", "unconditional", "random", "all"):
        return None
    if val.isdigit():
        idx = int(val)
        if 0 <= idx < len(class_names):
            return idx
        raise ValueError(f"Class index {idx} out of range 0..{len(class_names) - 1}")
    lower_names = [c.lower() for c in class_names]
    if val in lower_names:
        return lower_names.index(val)
    for i, name in enumerate(lower_names):
        if val in name or name in val:
            return i
    aliases = {
        "car": "automobile",
        "auto": "automobile",
        "vehicle": "automobile",
        "plane": "airplane",
        "jet": "airplane",
        "aircraft": "airplane",
        "boat": "ship",
        "vessel": "ship",
        "yacht": "ship",
        "puppy": "dog",
        "kitten": "cat",
        "pony": "horse",
        "toad": "frog",
        "lorry": "truck",
        "semi": "truck",
    }
    if val in aliases and aliases[val] in lower_names:
        return lower_names.index(aliases[val])
    raise ValueError(f"Unknown class '{class_arg}'. Available: {', '.join(class_names)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate images from a trained LittleDiff checkpoint.")
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    p.add_argument("--class", dest="class_name", type=str, default="all", help="Class name/index, 'all', 'random', or 'uncond'")
    p.add_argument("--blend_class", type=str, default="", help="Optional second class to blend with")
    p.add_argument("--blend_alpha", type=float, default=0.5, help="Weight of blend_class (0.0 to 1.0)")
    p.add_argument("--neg_class", type=str, default="", help="Optional negative class to steer away from")
    p.add_argument("--neg_scale", type=float, default=1.5, help="Negative guidance scale when --neg_class is set")
    p.add_argument("--morph_to", type=str, default="", help="Generate animated GIF morph from --class to --morph_to")
    p.add_argument("--morph_frames", type=int, default=12, help="Number of frames in animated morph GIF")
    p.add_argument("--count", type=int, default=16, help="Number of images to generate")
    p.add_argument("--steps", type=int, default=32, help="ODE integration steps")
    p.add_argument("--cfg", type=float, default=3.2, help="Classifier-Free Guidance scale")
    p.add_argument("--time_shift", type=float, default=1.0, help="SD3-style flow time shift (0.5..2.5)")
    p.add_argument("--solver", type=str, default="heun", choices=["euler", "heun", "midpoint"])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resolution", type=int, default=0, help="Target output resolution (e.g. 16, 32, 64, 128, 256; 0=native)")
    p.add_argument("--scale", type=int, default=0, help="Extra pixel display scale (0=auto)")
    p.add_argument("--resample", type=str, default="nearest", choices=["nearest", "lanczos"])
    p.add_argument("--init_image", type=str, default="", help="Optional input image path for img2img remix")
    p.add_argument("--strength", type=float, default=0.65, help="Remix noise strength (0.05..1.0)")
    p.add_argument("--filmstrip", action="store_true", help="Also save denoising progression strip for first image")
    p.add_argument("--out", type=str, default="", help="Output PNG path")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train.py first.")

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    model, ckpt = load_checkpoint(str(ckpt_path), device=device, use_ema=True)
    upscaler = load_upscaler(device=device)
    flow = RectifiedFlow()
    class_names = model.config.class_names
    target_res = args.resolution if args.resolution > 0 else model.config.image_size
    display_scale = args.scale if args.scale > 0 else (4 if target_res <= 32 else (2 if target_res <= 64 else 1))

    class_ids = None
    class_weights = None
    num_samples = max(1, args.count)
    nrow = None

    c_mode = args.class_name.strip().lower()
    if model.config.num_classes > 0:
        if args.blend_class.strip():
            id_a = resolve_class_id(args.class_name, class_names)
            id_b = resolve_class_id(args.blend_class, class_names)
            if id_a is None or id_b is None:
                raise ValueError("Both --class and --blend_class must be valid classes when blending.")
            alpha = max(0.0, min(1.0, args.blend_alpha))
            w = torch.zeros(model.config.num_classes + 1, dtype=torch.float32)
            w[id_a] = 1.0 - alpha
            w[id_b] = alpha
            class_weights = w
        elif c_mode == "all":
            cols = min(model.config.num_classes, 10)
            rows = max(1, (num_samples + cols - 1) // cols)
            class_ids = [c for _ in range(rows) for c in range(cols)]
            num_samples = len(class_ids)
            nrow = cols
        elif c_mode == "random":
            class_ids = torch.randint(0, model.config.num_classes, (num_samples,)).tolist()
        elif c_mode in ("uncond", "unconditional", "none"):
            class_ids = None
        else:
            cid = resolve_class_id(args.class_name, class_names)
            class_ids = cid

    init_tensor = None
    if args.init_image:
        init_pil = Image.open(args.init_image)
        init_tensor = pil_to_tensor(init_pil, model.config.image_size)

    if args.morph_to.strip():
        cid_a = resolve_class_id(args.class_name, class_names)
        cid_b = resolve_class_id(args.morph_to, class_names)
        seed_a = args.seed if args.seed is not None else int(time.time()) % 100000
        seed_b = seed_a + 1337
        t0 = time.time()
        morph_samples = flow.sample_morph(
            model=model,
            device=device,
            class_a=cid_a,
            class_b=cid_b,
            seed_a=seed_a,
            seed_b=seed_b,
            num_frames=args.morph_frames,
            steps=args.steps,
            cfg_scale=args.cfg,
            solver=args.solver,
            time_shift=args.time_shift,
        )
        elapsed = time.time() - t0
        morph_samples = apply_target_resolution(morph_samples, target_res, upscaler, device)
        pils = tensor_to_pil_list(morph_samples, scale=display_scale, resample=args.resample)
        loop_frames = pils + list(reversed(pils[1:-1]))
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = Path(args.out) if args.out else (GENERATED_DIR / f"morph_{args.class_name}_to_{args.morph_to}_{time.strftime('%Y%m%d_%H%M%S')}.gif")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        loop_frames[0].save(
            out_path,
            save_all=True,
            append_images=loop_frames[1:],
            duration=110,
            loop=0,
        )
        print(f"[LittleDiff] Saved {len(pils)}-frame looping morph GIF in {elapsed:.2f}s -> {out_path}")
        return

    neg_cid = resolve_class_id(args.neg_class, class_names) if args.neg_class.strip() else None

    t0 = time.time()
    samples, frames = flow.sample(
        model=model,
        num_samples=num_samples,
        device=device,
        class_ids=class_ids,
        class_weights=class_weights,
        neg_class_ids=neg_cid,
        neg_scale=args.neg_scale if neg_cid is not None else 0.0,
        steps=args.steps,
        cfg_scale=args.cfg if (class_ids is not None or class_weights is not None) else 1.0,
        time_shift=args.time_shift,
        solver=args.solver,
        seed=args.seed,
        init_image=init_tensor,
        strength=args.strength,
        capture_frames=8 if args.filmstrip else 0,
    )
    elapsed = time.time() - t0
    samples = apply_target_resolution(samples, target_res, upscaler, device)

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        tag = c_mode.replace(" ", "_") or "uncond"
        out_path = GENERATED_DIR / f"{tag}_{target_res}px_{stamp}.png"

    if num_samples == 1:
        img = tensor_to_pil_list(samples, scale=display_scale, resample=args.resample)[0]
    else:
        img = make_image_grid(
            samples,
            nrow=nrow,
            padding=3,
            pad_value=18,
            scale=display_scale,
            resample=args.resample,
        )
    img.save(out_path)
    sr_note = " + Neural SR" if (target_res > model.config.image_size and upscaler is not None) else ""
    print(f"[LittleDiff] Generated {num_samples} image(s) at {target_res}x{target_res}{sr_note} from epoch {ckpt.get('epoch', '?')} in {elapsed:.2f}s -> {out_path}")

    if args.filmstrip and frames:
        first_frames = torch.cat([f[1][:1] for f in frames], dim=0)
        first_frames = apply_target_resolution(first_frames, min(target_res, 128), upscaler, device)
        strip = make_image_grid(
            first_frames,
            nrow=len(frames),
            padding=3,
            pad_value=18,
            scale=display_scale if target_res <= 64 else 1,
            resample=args.resample,
        )
        strip_path = out_path.with_name(out_path.stem + "_filmstrip.png")
        strip.save(strip_path)
        print(f"[LittleDiff] Saved denoising filmstrip -> {strip_path}")


if __name__ == "__main__":
    main()
