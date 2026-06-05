@echo off
setlocal
cd /d "%~dp0\.."
powershell -NoProfile -ExecutionPolicy Bypass -File "experiments\resume_learning_followup_evaluation.ps1" %*
endlocal
