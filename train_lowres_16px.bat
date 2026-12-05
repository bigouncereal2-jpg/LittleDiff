@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --dataset cifar10 --image_size 16 --save_name lowres_16px.pt --batch_size 256 --epochs 25 --lr 5e-4 --min_lr 2e-5 --sample_every 5 --save_every 1 --resume latest %*
pause
