@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed. Run: winget install Python.Python.3.12
    pause
    exit /b 1
)

if not exist ".venv" (
    python -m venv .venv
)
call .venv\Scripts\activate.bat
pip install -r requirements.txt

if not exist ".env" (
    copy ".env.example" ".env" >nul
)

echo Starting AgentLens Workbench at http://localhost:8000
uvicorn agentlens.api:app --host 127.0.0.1 --port 8000 --reload
pause
