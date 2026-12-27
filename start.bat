@echo off
cd /d "%~dp0"

rem Start Ollama if available (local LLM backend)
where ollama >nul 2>nul
if %ERRORLEVEL% equ 0 (
    start "Ollama" ollama serve
) else (
    set OLLAMA_DIR=C:\Users\user\AppData\Local\Programs\Ollama
    if exist "%OLLAMA_DIR%\ollama.exe" (
        start "Ollama" "%OLLAMA_DIR%\ollama.exe" serve
    )
)

rem Start Backend - activate venv in this context, then launch uvicorn
call .venv\Scripts\activate.bat
start "Backend" uvicorn app.main:app --reload --port 8000

rem Start Frontend
cd /d "%~dp0\web"
start "Frontend" cmd /c npm run dev
cd /d "%~dp0"

timeout /t 4 /nobreak >nul
start http://localhost:5173

rem .\start.bat: paste in terminal to start the server
