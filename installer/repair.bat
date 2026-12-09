@echo off
rem Runs Riffmaker's setup again: reinstalls missing Python packages and finishes interrupted downloads.
rem Parts already on this PC are checked and kept. Usage: repair.bat [parts], e.g. repair.bat realvis,animagine
set "PARTS=%~1"
if "%PARTS%"=="" set "PARTS=forge,dreamshaper,face_finder,person_finder"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -Parts "%PARTS%"
