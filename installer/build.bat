@echo off
rem Builds installer\output\Riffmaker-Setup-<version>.exe from the last commit (exactly what is on GitHub).
rem Needs Inno Setup 6 (free, https://jrsoftware.org/isinfo.php).
setlocal
cd /d "%~dp0"
set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (echo Inno Setup 6 not found. & exit /b 1)
for /f "tokens=3 delims= " %%v in ('findstr /b "VERSION" ..\riffmaker\version.py') do set "RIFF_VERSION=%%~v"
if exist stage rmdir /s /q stage
mkdir stage
git -C .. archive --format=tar HEAD | tar -x -C stage
if errorlevel 1 (echo Copying the files failed. & exit /b 1)
"%ISCC%" /Q riffmaker.iss
if errorlevel 1 (echo Building the installer failed. & exit /b 1)
rmdir /s /q stage
echo Built output\Riffmaker-Setup-%RIFF_VERSION%.exe
