@echo off
setlocal
cd /d "%~dp0"
rem Native-resolution TAA + stock 2x Frame Generation, no DLSS SR.
rem Optional first argument: off, high or pt (RT preset).
set "RT=high"
if not "%~1"=="" set "RT=%~1"
call "%~dp0run_dlss_fg_rt.bat" "%RT%" off 2 0 static 0 0 1300 daylight pq
exit /b %ERRORLEVEL%
