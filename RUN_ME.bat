@echo off
title VTU Results Automation
color 0A

:: Change to the script's directory
cd /d "%~dp0"

:: ============================================================
::  If setup was already completed, skip everything and launch
:: ============================================================
if exist ".setup_complete" goto :launch

:: ============================================================
::  FIRST TIME SETUP (runs only once, ever)
:: ============================================================
echo.
echo  ======================================================
echo    VTU Results Automation System - First Time Setup
echo    Built by Rohit.R and Team
echo  ======================================================
echo.

:: -------- Step 1: Check if Python is installed --------
echo  [1/6] Checking for Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    color 0C
    echo.
    echo  =============================================
    echo   PYTHON IS NOT INSTALLED!
    echo  =============================================
    echo.
    echo  This project requires exactly Python 3.13.7
    echo.
    echo  Please follow these steps:
    echo    1. Go to https://www.python.org/downloads/release/python-3137/
    echo    2. Download the Windows Installer 64-bit
    echo    3. During installation, CHECK the box:
    echo       [x] "Add Python to PATH"
    echo    4. Complete the installation
    echo    5. Close this window and double-click RUN_ME.bat again
    echo.
    echo  =============================================
    echo.
    pause
    exit /b 1
)

:: -------- Step 2: Verify Python version is compatible --------
echo  [2/6] Verifying Python version...
for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
for /f "tokens=1,2 delims=." %%a in ("%PYVER%") do (
    set PYMAJOR=%%a
    set PYMINOR=%%b
)

:: Check exactly for Python 3.13
if %PYMAJOR% neq 3 (
    color 0C
    echo  ERROR: Python %PYVER% is not compatible.
    echo  This project requires Python 3.13 installed.
    echo  Please install Python 3.13.7 from Python.org
    pause
    exit /b 1
)
if %PYMINOR% neq 13 (
    color 0C
    echo  ERROR: Python %PYVER% is installed, but we strictly need Python 3.13
    echo  Please uninstall this version and install Python 3.13.7
    echo  from Python.org
    pause
    exit /b 1
)
echo        Python %PYVER% - Compatible!
echo.

:: -------- Step 3: Create virtual environment --------
echo  [3/6] Creating isolated virtual environment...
python -m venv vtu_env
if %errorlevel% neq 0 (
    color 0C
    echo  ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)
call vtu_env\Scripts\activate.bat
echo        Virtual environment created.
echo.

:: -------- Step 4: Install pip and all dependencies --------
echo  [4/6] Installing all dependencies (this may take a few minutes)...
echo        Please wait, do not close this window...
echo.
python -m pip install --upgrade pip >nul 2>&1

pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo        Retrying with --no-cache-dir...
    pip install --no-cache-dir -r requirements.txt
    if %errorlevel% neq 0 (
        color 0C
        echo.
        echo  ERROR: Failed to install dependencies.
        echo  Please check your internet connection and try again.
        echo  Then double-click RUN_ME.bat again.
        pause
        exit /b 1
    )
)
echo.
echo        All Python packages installed successfully!
echo.

:: -------- Step 5: Install Playwright Chromium browser --------
echo  [5/6] Installing Chromium browser for automation...
python -m playwright install chromium
if %errorlevel% neq 0 (
    color 0C
    echo  WARNING: Chromium install failed.
    echo  Try running this again with an internet connection.
    pause
    exit /b 1
)
echo        Chromium browser installed successfully!
echo.

:: -------- Step 6: Create Desktop Shortcuts --------
echo  [6/6] Creating desktop shortcuts...
set "SCRIPT_DIR=%~dp0"

:: Ensure folders exist before making shortcuts to them
if not exist "%SCRIPT_DIR%pdf_results" mkdir "%SCRIPT_DIR%pdf_results"
if not exist "%SCRIPT_DIR%excel_results" mkdir "%SCRIPT_DIR%excel_results"
if not exist "%SCRIPT_DIR%results" mkdir "%SCRIPT_DIR%results"

powershell -Command "$ws = New-Object -ComObject WScript.Shell; $desktop = [Environment]::GetFolderPath('Desktop'); $s = $ws.CreateShortcut($desktop + '\VTU Results Automation.lnk'); $s.TargetPath = '%SCRIPT_DIR%RUN_ME.bat'; $s.WorkingDirectory = '%SCRIPT_DIR%'; $s.IconLocation = 'shell32.dll,14'; $s.Description = 'Launch VTU Results Automation System'; $s.Save(); $s2 = $ws.CreateShortcut($desktop + '\VTU PDFs.lnk'); $s2.TargetPath = '%SCRIPT_DIR%pdf_results'; $s2.Save(); $s3 = $ws.CreateShortcut($desktop + '\VTU Excel Results.lnk'); $s3.TargetPath = '%SCRIPT_DIR%excel_results'; $s3.Save(); $s4 = $ws.CreateShortcut($desktop + '\VTU JSON Summaries.lnk'); $s4.TargetPath = '%SCRIPT_DIR%results'; $s4.Save()"

if %errorlevel% neq 0 (
    echo        Could not create desktop shortcuts automatically.
) else (
    echo        4 Desktop shortcuts created!
    echo        Look for "VTU Results Automation" and the result folders on your Desktop.
)
echo.

:: -------- Mark setup as complete (never run setup again) --------
echo Setup completed on %date% at %time% > .setup_complete
echo.
echo  ======================================================
echo    SETUP COMPLETE! Launching the application now...
echo    A shortcut has been placed on your Desktop.
echo    From now on, just double-click the Desktop icon!
echo  ======================================================
echo.
timeout /t 3 /nobreak >nul
goto :launch

:: ============================================================
::  LAUNCH (runs every time after first setup)
:: ============================================================
:launch
call vtu_env\Scripts\activate.bat 2>nul

echo.
echo  ======================================================
echo    VTU Results Automation System
echo    Starting... Opening browser automatically.
echo  ======================================================
echo.
echo  Press Ctrl+C or close this window to stop the server.
echo.

:: Open browser automatically after a short delay
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:5000" 2>nul

:: Start the Flask app
python vtu-automated-results.py

pause
