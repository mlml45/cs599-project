@echo off
setlocal

cd /d "%~dp0src"

set "PYTHON_EXE=D:\Anaconda\install\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

echo Starting web server...
echo Root: %cd%
echo Python: %PYTHON_EXE%
echo URL: http://127.0.0.1:8000
echo.

"%PYTHON_EXE%" main.py --web --host 127.0.0.1 --port 8000 --no-browser
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Web server exited with code %EXIT_CODE%.
    echo If port 8000 is occupied, close the old process and try again.
    pause
)

endlocal
