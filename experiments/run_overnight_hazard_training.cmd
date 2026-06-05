@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_overnight_hazard_training.ps1" %*
exit /b %ERRORLEVEL%
