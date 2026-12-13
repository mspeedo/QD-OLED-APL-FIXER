@echo off
setlocal
cd /d "%~dp0"
rem run_twilight.bat [dlss] [fg] [fps] [camera] [width] [height] [peak_nits] [mode]
call run_d3d12.bat "%~1" "%~2" "%~3" "%~4" "%~5" "%~6" "%~7" twilight "%~8"
exit /b %errorlevel%
