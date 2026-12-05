@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --dataset cifar10 --image_size 32 --model_size ultra --save_name model_ultra_32px.pt --batch_size 64 --grad_accum 2 --lr 1.5e-4 --min_lr 1e-5 --ema_decay 0.9995 --epochs 100 --sample_every 5 --save_every 1 --resume latest %*
pause
