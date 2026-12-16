@echo off
echo =========================================================
echo   Training Cotton Leaf Disease CNN Model
echo   Dataset directory: backend\dataset\train
echo =========================================================
cd /d "%~dp0"

:: Prevent Windows Permission Denied on C:\Users\...\.keras\keras.json
set KERAS_HOME=%TEMP%\keras
if not exist "%TEMP%\keras" mkdir "%TEMP%\keras"

IF EXIST "%~dp0.venv\Scripts\python.exe" (
    echo [INFO] Using virtual environment Python (.venv)...
    "%~dp0.venv\Scripts\python.exe" backend\training\train_model.py %*
    GOTO DONE
)

echo [INFO] Virtualenv not found. Running with system Python...
cd /d "%~dp0backend"
py -3.13 training\train_model.py %*
if %ERRORLEVEL% NEQ 0 (
    python training\train_model.py %*
)

:DONE
pause
