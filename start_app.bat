
@echo off
title Handwritten Prescription OCR System
cd /d "%~dp0"
echo ============================================================
echo   Starting Handwritten Prescription OCR Web Application...
echo   URL: http://127.0.0.1:5000
echo ============================================================
if exist ".venv\Scripts\python.exe" (
    start "" http://127.0.0.1:5000
    ".venv\Scripts\python.exe" app.py
) else (
    start "" http://127.0.0.1:5000
    python app.py
)
pause
