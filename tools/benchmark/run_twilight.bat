@echo off
setlocal
cd /d "%~dp0"
rem run_twilight.bat [dlss] [fg] [fps] [camera] [width] [height] [peak_nits] [mode]
if not exist "Textures\TwilightLake.rgba" (
    echo Extract the full benchmark ZIP including the Textures folder.
    pause
    exit /b 1
)
call run_d3d12.bat "%~1" "%~2" "%~3" "%~4" "%~5" "%~6" "%~7" twilight "%~8"
exit /b %errorlevel%
