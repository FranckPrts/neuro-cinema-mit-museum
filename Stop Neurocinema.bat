@echo off
rem Staff stop button (Windows): double-click to run scripts\nc-cleanup.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\nc-cleanup.ps1"
pause
