# LittleDiff

From-scratch generative Image AI built entirely in PyTorch with **Rectified Flow (Flow Matching)**, **Spatial Cross-Attention Free-Text Prompting (`TextFlowUNet`)**, **Class-Conditional Flow U-Net (`FlowUNet`)**, **From-Scratch Neural Super-Resolution (`SuperResNet2x`)**, and a **Dark-Mode Local Web Studio**.

No pretrained image weights or external text encoders are used anywhere: every layer (including the tokenizer, Transformer text encoder, Flow U-Net, and 2x upscaler) is defined and trained from random initialization.

## Sample Outputs

**Free-Text Prompt AI (`TextFlowUNet`, Epoch 6)**
![Free-Text Prompt AI Samples](assets/t2i_samples.png)

**Mega Mix 63-Class Flow U-Net (`FlowUNet`, Epoch 16)**
![Mega Mix Samples](assets/megamix_samples.png)

## Key Features

- **True Free-Text Prompt AI (`text_model.py`, `train_text2img.py`)**: From-scratch tokenizer (`6,144` vocab), 4-layer Transformer Text Encoder, Spatial Cross-Attention U-Net, and auxiliary Contrastive CLIP alignment loss trained on Flickr30k human captions + caption-enriched MegaMix (`307,894` slots / `1,010,960` captions).
- **From-Scratch Vision Reader & Describer AI (`vision_model.py`, `train_vision.py`)**: 22.6M-parameter Conv-ViT Vision-Language model (`LittleVisionNet`) that reads any uploaded or generated image, identifies what it is (Top-5 63-class recognition + Photograph vs. Drawing detection), supports custom Zero-Shot concept matching (Mini-CLIP), analyzes dominant colors/lighting, and generates full English descriptions via Beam Search.
- **Multi-Size Class-Conditional Flow U-Net (`model.py`, `train.py`)**: `base` (9.6M), `medium` (22.3M), `large` (39.6M), `xl` (68.0M), and `ultra` (115.5M) parameter configs across CIFAR-10, CIFAR-100, Tiny-ImageNet, QuickDraw Sketches, STL-10, Anime, WikiArt, and custom datasets.
- **From-Scratch Neural Super-Resolution (`upscaler.py`)**: `SuperResNet2x` RCAB + PixelShuffle upscaler supporting `16x16` up to `256x256` output resolutions.
- **Dark-Mode Local Web Studio (`studio.py`, `studio_ui.html`)**:
  - **Create**: Prompt-first hero bar, 1-click prompt ideas, real-time step-by-step live denoising preview (`Noise -> Image` & `Dream Preview`), click-to-zoom lightbox, 1-click SLERP variations, denoising filmstrips, and session history.
  - **Inpaint Brush**: Paint a mask directly over any image and run Flow RePaint to redraw only the masked region.
  - **Morph GIF**: Smooth SLERP noise + conditioning interpolation exporting looping animated `.gif` files.
  - **Remix Image (Img2Img)**: Transform any uploaded or generated image with controllable flow noise strength.
  - **Training Lab**: Train or continue existing checkpoints by time budget or epoch count, monitor live loss charts, and scrub epoch validation snapshots.
- **Fast Modern GPU Training**: Pure-BF16 compute with FP32 master weights, Flash/cuDNN SDPA attention, fused AdamW, and `_foreach_lerp_` EMA.

## Quick Start

### 1. Install Dependencies (Python 3.10+ & CUDA GPU recommended)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Launch the Web Studio

Double-click `run_studio.bat` or run:

```bash
python studio.py
```

Your browser will open `http://127.0.0.1:7860`.

### 3. Train or Fine-Tune

**Free-Text Prompt AI (32px, Medium):**
```bash
python train_text2img.py --image_size 32 --model_size medium --save_name text2img_medium_32px.pt --epochs 20 --resume latest
```

**Class-Conditional Mega Mix (32px, Large):**
```bash
python train.py --dataset mega_mix --image_size 32 --model_size large --save_name megamix_large_32px.pt --epochs 30 --resume latest
```

**Fine-Tune on Your Own Custom Image Folder:**
```bash
python train.py --dataset custom --data_dir "C:\path\to\images" --image_size 64 --epochs 50 --resume latest
```
Subfolders inside `--data_dir` are automatically used as class labels; a flat image folder trains unconditionally.

**CLI Image Generation:**
```bash
python generate.py --class "border terrier" --count 9 --steps 32 --cfg 3.5 --resolution 128 --filmstrip
```

## License (Non-Commercial Only)

Licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**. See [LICENSE](LICENSE) for full terms.

- **Allowed**: Download, run locally, inspect, modify, and fine-tune for personal, educational, or non-commercial research use.
- **Not Allowed**: Selling this software, selling trained or fine-tuned weights, or any commercial use/paid hosting without explicit written permission from the copyright holder.

## Contributors

- **large toe** ([@bigouncereal2-jpg](https://github.com/bigouncereal2-jpg)): Creator & Project Lead
- **Google Gemini**: Co-author & Engineering Contributor
