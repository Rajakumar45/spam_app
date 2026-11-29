@echo off
title Spam Message Detector
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo  Python is not installed or not added to PATH.
    echo  Install Python 3.11 from https://www.python.org/downloads/
    echo  and TICK "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b
)

if not exist venv (
    echo Creating virtual environment - first time only...
    python -m venv venv
)
call venv\Scripts\activate.bat

if not exist venv\installed.txt (
    echo Installing libraries - first time only, takes 3-5 minutes...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Installation failed. Check your internet connection and try again.
        pause
        exit /b
    )
    echo done> venv\installed.txt
)

echo.
echo  Starting the app... it will open in your browser.
echo  Keep this window open. Close it to stop the app.
echo.
streamlit run app.py
pause
