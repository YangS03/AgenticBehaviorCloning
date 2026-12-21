@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\playground\Start-Playground.ps1" -Scene "%~dp0scene.json"
pause
