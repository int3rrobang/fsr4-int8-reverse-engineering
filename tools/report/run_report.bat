@echo off
rem SPDX-License-Identifier: MIT
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_report.ps1" %*
set "RC=%ERRORLEVEL%"
rem Pause when double-clicked (no arguments) so the summary stays visible.
if "%~1"=="" pause
exit /b %RC%
