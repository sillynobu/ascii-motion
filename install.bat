@echo off
set PYGAME_HIDE_SUPPORT_PROMPT=1
py -m pip install numpy pyinstaller
if errorlevel 1 goto failed
py -c "import pygame" >nul 2>&1
if errorlevel 1 (
    echo Installing pygame...
    py -m pip install --only-binary=:all: pygame >nul 2>&1
    if errorlevel 1 (
        echo pygame has no build for this Python yet, installing pygame-ce instead.
        py -m pip install pygame-ce
    )
)
py -c "import numpy, pygame, PyInstaller"
if errorlevel 1 goto failed
echo.
echo All modules installed. Every ascii art script here is ready:
for %%f in ("%~dp0*.py") do echo   py %%~nxf
pause
exit /b 0

:failed
echo.
echo Install failed, see the error above.
pause
exit /b 1
