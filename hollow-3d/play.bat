@echo off
cd /d "%~dp0"
python hollow.py
if errorlevel 1 (
    echo.
    echo Could not start HOLLOW. It needs Python with pygame and numpy:
    echo     pip install pygame numpy
    pause
)
