@echo off
title Riffmaker
cd /d "%~dp0"
echo Starting Riffmaker... your browser will open in a moment.
echo Keep this window open while you use Riffmaker. Close it to quit.
echo.
"venv\Scripts\python.exe" app.py --open
echo.
echo Riffmaker stopped.
pause
