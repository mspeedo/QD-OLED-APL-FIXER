@echo off
setlocal
cd /d "%~dp0"
rem Native-resolution TAA + experimental 4x MFG, no DLSS SR.
rem Explicit opt-in; requires user-supplied MFG\version.dll. See README.txt.
rem Optional first argument: off, high or pt (RT preset).
set "RT=high"
if not "%~1"=="" set "RT=%~1"
call "%~dp0run_dlss_fg_rt.bat" "%RT%" off 4 0 static 0 0 1300 daylight pq mfg
exit /b %ERRORLEVEL%
