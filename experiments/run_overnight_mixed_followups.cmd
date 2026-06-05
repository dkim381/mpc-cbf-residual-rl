@echo off
setlocal
cd /d "%~dp0\.."
powershell -NoProfile -ExecutionPolicy Bypass -File "experiments\run_overnight_mixed_followups.ps1" %*
endlocal
