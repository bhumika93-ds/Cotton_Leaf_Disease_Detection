@echo off
echo =========================================================
echo   Starting Cotton Leaf Disease Detection Frontend (Port 8000)
echo   Opening: http://localhost:8000/index.html
echo =========================================================
cd /d "%~dp0"

REM Open browser after 1s delay without nested cmd quotes
start "" /b powershell -NoProfile -Command "Start-Sleep -Seconds 1; Start-Process 'http://localhost:8000/index.html'" >nul 2>nul

if exist "%~dp0.venv\Scripts\python.exe" goto USE_VENV
goto USE_PYTHON

:USE_VENV
echo [INFO] Starting static HTTP server on port 8000 using .venv...
"%~dp0.venv\Scripts\python.exe" -m http.server 8000
goto CHECK_ERR

:USE_PYTHON
echo [INFO] Starting static HTTP server on port 8000 using system python...
python -m http.server 8000
goto CHECK_ERR

:CHECK_ERR
if errorlevel 1 goto SHOW_ERR
goto DONE

:SHOW_ERR
echo.
echo [ERROR] Frontend HTTP server stopped unexpectedly.
echo [HINT] Check if port 8000 is already in use.
pause

:DONE
