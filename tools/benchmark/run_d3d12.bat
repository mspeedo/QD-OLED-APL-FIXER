@echo off
setlocal
cd /d "%~dp0"
rem Usage: run_d3d12.bat [dlss] [fg] [fps] [camera] [width] [height] [peak_nits] [lighting] [mode]
set "DLSS=off"
set "FG=1"
set "FPS=120"
set "CAMERA=static"
rem Zero uses the host's normal monitor-relative interactive window size.
set "WIDTH=0"
set "HEIGHT=0"
set "PEAK=1300"
set "LIGHTING=daylight"
set "MODE=pq"
if not "%~1"=="" set "DLSS=%~1"
if not "%~2"=="" set "FG=%~2"
if not "%~3"=="" set "FPS=%~3"
if not "%~4"=="" set "CAMERA=%~4"
if not "%~5"=="" set "WIDTH=%~5"
if not "%~6"=="" set "HEIGHT=%~6"
if not "%~7"=="" set "PEAK=%~7"
if not "%~8"=="" set "LIGHTING=%~8"
if not "%~9"=="" set "MODE=%~9"
if not exist "BenchmarkHost12.exe" (
    echo [ERROR] BenchmarkHost12.exe missing. Extract the complete benchmark ZIP.
    pause
    exit /b 1
)
if /I not "%DLSS%"=="off" goto check_runtime
if not "%FG%"=="1" goto check_runtime
goto launch
:check_runtime
for %%F in (sl.interposer.dll sl.common.dll sl.dlss.dll sl.dlss_g.dll sl.reflex.dll sl.pcl.dll nvngx_dlss.dll nvngx_dlssg.dll) do (
    if not exist "Streamline\%%F" (
        echo [ERROR] Streamline\%%F missing. Run install_streamline.bat first.
        pause
        exit /b 1
    )
)
:launch
echo Native D3D12 preview: %MODE% ^| DLSS %DLSS% ^| FG %FG%x
echo Output size: %WIDTH%x%HEIGHT% ^(0 = automatic interactive dimension^)
echo Render FPS cap: %FPS% ^| peak %PEAK% nits ^| %CAMERA% ^| %LIGHTING%
echo Press Escape or close the window to exit.
if not exist "dxgi.dll" echo [INFO] No ReShade dxgi.dll: running host without shader instrumentation.
BenchmarkHost12.exe --mode "%MODE%" --width "%WIDTH%" --height "%HEIGHT%" --fps "%FPS%" --camera "%CAMERA%" --lighting "%LIGHTING%" --peak-nits "%PEAK%" --dlss "%DLSS%" --framegen "%FG%"
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo [ERROR] BenchmarkHost12 exited with code %RC%. Review the console and ReShade.log if installed.
    pause
)
exit /b %RC%
