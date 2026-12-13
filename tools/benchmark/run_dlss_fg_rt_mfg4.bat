@echo off
setlocal
cd /d "%~dp0"
rem Explicit opt-in: requires user-supplied MFG\version.dll. See README.txt.
call "%~dp0run_dlss_fg_rt.bat" high quality 4 0 static 0 0 1300 daylight pq mfg
exit /b %ERRORLEVEL%
