@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --dataset stl10 --image_size 64 --save_name highres_64px.pt --batch_size 48 --max_minutes 30 --lr 3e-4 --min_lr 2e-5 --sample_every 5 --save_every 1 --resume latest %*
pause
