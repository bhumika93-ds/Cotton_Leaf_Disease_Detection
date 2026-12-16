@echo off
echo =========================================================
echo   Starting Cotton Leaf Disease Detection Flask Backend
echo   Server URL: http://localhost:5000 (and http://127.0.0.1:5000)
echo =========================================================
cd /d "%~dp0"

REM Ensure Python logs appear immediately without stdout buffering
set PYTHONUNBUFFERED=1

REM Prevent Windows Permission Denied on user-home .keras directory
set "KERAS_HOME=%TEMP%\keras"
if not exist "%KERAS_HOME%" mkdir "%KERAS_HOME%"

if exist "%~dp0.venv\Scripts\python.exe" goto USE_VENV
where py >nul 2>nul
if %ERRORLEVEL% EQU 0 goto USE_PY
goto USE_PYTHON

:USE_VENV
echo [INFO] Using virtual environment Python (.venv)...
"%~dp0.venv\Scripts\python.exe" app.py
goto CHECK_ERR

:USE_PY
echo [INFO] Virtualenv not found. Using Python launcher (py)...
py -3.11 app.py
goto CHECK_ERR

:USE_PYTHON
echo [INFO] Using system python...
python app.py
goto CHECK_ERR

:CHECK_ERR
if errorlevel 1 goto SHOW_ERR
goto DONE

:SHOW_ERR
echo.
echo [ERROR] Flask backend stopped unexpectedly.
echo [HINT] Check if port 5000 is already in use or if a dependency is missing.

:DONE
pause
