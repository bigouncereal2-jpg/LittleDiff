@echo off
cd /d "%~dp0"
if "%~1"=="" (
    ".venv\Scripts\python.exe" generate.py --class all --count 20 --filmstrip
) else (
    ".venv\Scripts\python.exe" generate.py %*
)
pause
