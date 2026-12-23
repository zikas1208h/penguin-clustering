@echo off
setlocal
cd /d "%~dp0"

set "VENV_PYW=C:\Users\LEMO\.gemini\antigravity\scratch\penguin-clustering\.venv\Scripts\pythonw.exe"
set "VENV_PY=C:\Users\LEMO\.gemini\antigravity\scratch\penguin-clustering\.venv\Scripts\python.exe"

if exist "%VENV_PYW%" (
    start "" "%VENV_PYW%" "%~dp0desktop_app.py"
    exit /b 0
)
if exist "%VENV_PY%" (
    start "" "%VENV_PY%" "%~dp0desktop_app.py"
    exit /b 0
)
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw "%~dp0desktop_app.py"
    exit /b 0
)
python "%~dp0desktop_app.py"
