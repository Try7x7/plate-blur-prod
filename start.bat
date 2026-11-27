@echo off
setlocal
set OMP_WAIT_POLICY=PASSIVE
set KMP_BLOCKTIME=0

:loop
.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
if %errorlevel%==88 (
    echo [start.bat] Watchdog requested restart (exit 88). Restarting in 2s...
    timeout /t 2 /nobreak >nul
    goto loop
)
pause
