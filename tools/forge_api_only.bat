@echo off
rem Starts Stable Diffusion Forge in API-only mode for Riffmaker:
rem no browser tab, separate port (7861) so it never clashes with a normal Forge session.
rem Riffmaker sets: RIFF_FORGE = the Forge folder (one-click package: environment.bat + webui\),
rem RIFF_ROOT = Riffmaker's folder (character LoRAs in loras\, extra picture models in models\checkpoints\),
rem RIFF_CKPT = the picture model to load (this Forge can't switch models through its API).
rem Started by hand, it reads the Forge folder from riffmaker_settings.json.
if not defined RIFF_ROOT for %%i in ("%~dp0..") do set "RIFF_ROOT=%%~fi"
if not defined RIFF_FORGE for /f "usebackq delims=" %%i in (`""%RIFF_ROOT%\venv\Scripts\python.exe" "%RIFF_ROOT%\tools\get_setting.py" forge_dir"`) do set "RIFF_FORGE=%%i"
call "%RIFF_FORGE%\environment.bat"
cd /d "%RIFF_FORGE%\webui"
set COMMANDLINE_ARGS=--api --nowebui --port 7861 --lora-dir "%RIFF_ROOT%\loras" --ckpt-dir "%RIFF_ROOT%\models\checkpoints"
if defined RIFF_CKPT set COMMANDLINE_ARGS=%COMMANDLINE_ARGS% --ckpt "%RIFF_CKPT%"
call webui.bat
