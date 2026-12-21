@echo off
setlocal
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start.ps1" %*
set "launch_result=%ERRORLEVEL%"
echo.
echo Editor stopped. Press any key to close.
pause >nul
exit /b %launch_result%
