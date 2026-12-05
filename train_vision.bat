@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train_vision.py --image_size 64 --model_size medium --save_name vision_describer_64px.pt --epochs 12 --batch_size 128 --epoch_samples 60000 --resume latest %*
pause
