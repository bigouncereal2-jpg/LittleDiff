@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train_text2img.py --image_size 32 --model_size medium --save_name text2img_medium_32px.pt --flickr_shards 4 --batch_size 128 --epoch_samples 50000 --epochs 60 --lr 3e-4 --min_lr 1.5e-5 --sample_every 2 --resume latest %*
pause
