@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PARKING_PYTHON=..\parking-occupancy\.venv\Scripts\pythonw.exe"
if exist "..\src\parking\__init__.py" set "PARKING_PYTHON=..\.venv\Scripts\pythonw.exe"
if not exist "%PARKING_PYTHON%" (
    echo Could not find the parking-occupancy .venv Python environment.
    pause
    exit /b 1
)
start "" "%PARKING_PYTHON%" -B -X utf8 "%~dp0app.py"
