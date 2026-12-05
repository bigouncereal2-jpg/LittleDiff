@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" studio.py %*
pause
