@echo off
setlocal
cd /d "%~dp0\.."
powershell -NoProfile -ExecutionPolicy Bypass -File "experiments\run_overnight_learning_followups.ps1" %*
endlocal
