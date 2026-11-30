@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 未找到 .venv，请先运行: python -m venv .venv ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)
start "baoyan-rag server" cmd /k ".venv\Scripts\python.exe serve.py"
timeout /t 3 >nul
start "" http://127.0.0.1:8765
exit /b 0
