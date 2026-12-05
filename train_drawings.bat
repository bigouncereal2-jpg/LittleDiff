@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --dataset drawings --image_size 64 --model_size base --save_name drawings_base_64px.pt --batch_size 64 --grad_accum 2 --lr 3e-4 --min_lr 2e-5 --ema_decay 0.9995 --epochs 40 --sample_every 3 --save_every 1 --resume latest %*
pause
