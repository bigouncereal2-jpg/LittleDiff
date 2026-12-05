@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --dataset mega_mix --image_size 32 --model_size large --save_name megamix_large_32px.pt --batch_size 128 --grad_accum 1 --lr 2e-4 --min_lr 1e-5 --ema_decay 0.9995 --epochs 60 --sample_every 3 --save_every 1 --resume latest %*
pause
