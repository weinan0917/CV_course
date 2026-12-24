@echo off
setlocal
set "PROJECT_DIR=%~dp0"
set "ENV_DIR=%PROJECT_DIR%support\env"
set "PYTHON_EXE=%ENV_DIR%\python.exe"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"

if /I "%~1"=="--setup" (
    call :setup
    exit /b
)

if not exist "%PYTHON_EXE%" (
    call :setup
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" -I -B -X utf8 "%PROJECT_DIR%run.py" %*
exit /b %errorlevel%

:setup
if not exist "%PYTHON_EXE%" (
    where conda >nul 2>&1
    if errorlevel 1 (
        echo Conda was not found. Open an Anaconda Prompt and run this script again.
        exit /b 1
    )
    call conda create --prefix "%ENV_DIR%" python=3.10 pip -y
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" -I -B -m pip show opencv-python >nul 2>&1
if not errorlevel 1 (
    "%PYTHON_EXE%" -I -B -m pip uninstall -y opencv-python opencv-contrib-python
    if errorlevel 1 exit /b 1
)
"%PYTHON_EXE%" -I -B -m pip install -r "%PROJECT_DIR%support\requirements.txt"
if errorlevel 1 exit /b 1
"%PYTHON_EXE%" -I -B -m pip install --no-deps facenet-pytorch==2.6.0
exit /b %errorlevel%
