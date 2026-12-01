@echo off
rem Launcher for the local Baoyan policy RAG app.
rem Waits for the full index (about 10s) to load before opening the browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv - run: python -m venv .venv ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul
if not errorlevel 1 goto ready
start "baoyan-rag server" /min cmd /k ".venv\Scripts\python.exe serve.py"
set /a tries=0
:wait
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul
if not errorlevel 1 goto ready
set /a tries+=1
if %tries% GEQ 40 goto ready
timeout /t 1 >nul
goto wait
:ready
start "" http://127.0.0.1:8765
exit /b 0
