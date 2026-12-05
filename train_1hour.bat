@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --resume latest --max_minutes 60 --lr 3e-4 --min_lr 2e-5 --ema_decay 0.9995 --sample_every 3 --save_every 1 --archive_every 10 %*
pause
