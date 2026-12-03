@echo off
setlocal
title Offline RAG Assistant
cd /d "%~dp0"

where ollama >nul 2>nul
if errorlevel 1 (
    echo Ollama is not installed. Get it from https://ollama.com/download and run this again.
    pause
    exit /b 1
)

if not exist .venv (
    echo [1/5] Creating virtual environment...
    py -3.11 -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate.bat

echo [2/5] Installing dependencies (first run only takes a while)...
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q -r requirements.txt

echo [3/5] Starting Ollama...
tasklist /FI "IMAGENAME eq ollama.exe" 2>nul | find /I "ollama.exe" >nul
if errorlevel 1 (
    start "" /B ollama serve
    timeout /t 5 /nobreak >nul
)

if "%LLM_MODEL%"=="" set LLM_MODEL=phi4-mini
ollama list | findstr /I "%LLM_MODEL%" >nul
if errorlevel 1 (
    echo Downloading %LLM_MODEL% ^(one time, about 2.5 GB^)...
    ollama pull %LLM_MODEL%
)

echo [4/5] Updating the document index...
python -m app.indexer

echo [5/5] Starting the assistant on http://localhost:8000
start "" http://localhost:8000
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
pause
