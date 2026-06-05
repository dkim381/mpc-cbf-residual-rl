@echo off
setlocal
cd /d "%~dp0\.."
powershell -NoProfile -ExecutionPolicy Bypass -File "experiments\run_mixed120k_alpha_sweep.ps1" %*
endlocal
