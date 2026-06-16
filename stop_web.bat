@echo off
setlocal

cd /d "%~dp0src"
set "PORT=8000"
set "FOUND="

for /f "delims=" %%P in ('powershell -NoProfile -Command "$pids = Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue ^| Select-Object -ExpandProperty OwningProcess -Unique; $pids ^| ForEach-Object { $_ }"') do (
    set "FOUND=1"
    echo Stopping PID %%P on port %PORT%...
    taskkill /PID %%P /F
)

if not defined FOUND (
    echo No listening process found on port %PORT%.
) else (
    echo Done.
)

echo.
pause

endlocal
