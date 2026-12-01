@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 未找到 .venv，请先运行: python -m venv .venv ^&^& pip install -r requirements.txt
  pause
  exit /b 1
)
rem 服务已在运行时直接开浏览器，避免重复双击造成端口冲突
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul
if errorlevel 1 (
  start "baoyan-rag server" /min cmd /k ".venv\Scripts\python.exe serve.py"
) else (
  goto ready
)

rem 全量索引加载约 10 秒，等端口真正就绪再打开浏览器（最多 40 秒）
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
