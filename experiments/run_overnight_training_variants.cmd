@echo off
setlocal
cd /d "%~dp0\.."
powershell -NoProfile -ExecutionPolicy Bypass -File "experiments\run_overnight_training_variants.ps1" %*
endlocal
