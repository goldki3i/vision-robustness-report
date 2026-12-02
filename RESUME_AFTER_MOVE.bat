@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PY=C:\Users\gbhjb\anaconda3\envs\cv\python.exe
if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  pause
  exit /b 1
)
echo Do NOT close this window until it says DONE. Keep the charger connected.
"%PY%" -u resume_after_move.py
echo.
pause
