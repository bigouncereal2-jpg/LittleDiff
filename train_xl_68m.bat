@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --dataset cifar10 --image_size 32 --model_size xl --save_name model_xl_32px.pt --batch_size 96 --grad_accum 1 --lr 1.8e-4 --min_lr 1e-5 --ema_decay 0.9995 --epochs 120 --sample_every 5 --save_every 1 --resume latest %*
pause
