@echo off
rem Normal entry: current checkout code and frontend on cuda:0 (see ..\..\playground\Start-Playground.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\playground\Start-Playground.ps1" -Scene "%~dp0scene.json" -Device cuda:0
pause
