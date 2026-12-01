@echo off
rem Install or update TDMS Viewer for this Windows user: double-click this file.
rem No administrator rights needed. Needs Python 3.10 or later (python.org).
rem Options go to install-windows.ps1, for example: install-windows.cmd -Uninstall
rem In a terminal, run install-windows.ps1 directly (this file waits for a key at the end).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-windows.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo Installation failed (exit code %RC%). See the messages above.
pause
exit /b %RC%
