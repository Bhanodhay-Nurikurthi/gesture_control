@echo off
cd /d "%~dp0"
py -u gesture_control.py
if errorlevel 1 (
    echo.
    echo Application exited with an error. Press any key to close...
    pause >nul
)
