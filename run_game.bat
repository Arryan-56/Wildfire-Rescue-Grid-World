@echo off
title Wildfire Rescue Grid World - RL Application
echo ======================================================================
echo Launching Wildfire Rescue Grid World (Pygame)...
echo ======================================================================
python game.py
if errorlevel 1 (
    echo.
    echo [ERROR] Game encountered an error or failed to launch.
    pause
)
