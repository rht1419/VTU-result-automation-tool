@echo off
title VTU Results Automation - Environment Wiper
color 0C

echo ======================================================
echo    VTU Results Automation - Environment Wiper
echo ======================================================
echo.
echo WARNING: This will completely uninstall all Python packages
echo related to this project globally on this PC.
echo.
echo Use this only to clean up old, broken installations before
echo running the new RUN_ME.bat setup.
echo.
pause

echo.
echo [1/3] Uninstalling old global dependencies...
python -m pip uninstall -y -r requirements.txt
python -m pip uninstall -y flask flask-socketio playwright torch torchvision pillow PyPDF2 pandas openpyxl numpy albumentations scikit-learn

echo.
echo [2/3] Cleaning up old Playwright browsers...
python -m playwright uninstall --all

echo.
echo [3/3] Removing old virtual environment and setup markers...
if exist "vtu_env" (
    rmdir /s /q "vtu_env"
)
if exist ".setup_complete" (
    del /f /q ".setup_complete"
)

echo.
echo ======================================================
echo CLEANUP COMPLETE! 
echo ======================================================
echo.
echo The PC is now a clean slate. 
echo You can now safely double-click RUN_ME.bat to do a fresh install!
echo.
pause
