@echo off
cd /d "%~dp0"
rem Use the Python named in THERMOFM_PYTHON if set (for example a virtual environment), otherwise "python".
if "%THERMOFM_PYTHON%"=="" set THERMOFM_PYTHON=python
"%THERMOFM_PYTHON%" -c "import flask, pymupdf, pypdf" 2>nul
if errorlevel 1 (
  echo This Python is missing packages the assistant needs. Run this once, then start again:
  echo     "%THERMOFM_PYTHON%" -m pip install -r requirements.txt
  pause
  exit /b 1
)
start "" http://127.0.0.1:5055
"%THERMOFM_PYTHON%" app.py
pause
