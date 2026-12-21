@echo off
rem Articulation handles test scene on the current checkout, cpu (pass -Device cuda:0 to Start.ps1 for CUDA).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start.ps1" %*
pause
