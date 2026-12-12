@echo off
setlocal
cd /d "%~dp0"
rem Real Hardware DXR 1.1 Raytracing + Async Compute + DLSS Quality + 2x FG.
rem Default: uncapped (FPS=0) so true GPU-bound Shader ON vs OFF FPS loss is measurable.
rem Optional arguments: [rt_mode] [dlss] [fg] [fps] [camera] [width] [height] [peak_nits] [lighting] [mode] [mfg]
set "RT=high"
set "DLSS=quality"
set "FG=2"
set "FPS=0"
set "CAMERA=static"
set "WIDTH=0"
set "HEIGHT=0"
set "PEAK=1300"
set "LIGHTING=daylight"
set "MODE=pq"
set "MFG_ARG="
if not "%~1"=="" set "RT=%~1"
if not "%~2"=="" set "DLSS=%~2"
if not "%~3"=="" set "FG=%~3"
if not "%~4"=="" set "FPS=%~4"
if not "%~5"=="" set "CAMERA=%~5"
if not "%~6"=="" set "WIDTH=%~6"
if not "%~7"=="" set "HEIGHT=%~7"
if not "%~8"=="" set "PEAK=%~8"
if not "%~9"=="" set "LIGHTING=%~9"
shift
if not "%~9"=="" set "MODE=%~9"
shift
if /I "%~9"=="mfg" set "MFG_ARG=--mfg-unlocker"
if defined MFG_ARG if not exist "MFG\version.dll" (
    echo [ERROR] Experimental MFG unlocker missing: MFG\version.dll. See README.txt.
    pause
    exit /b 1
)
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
echo Native D3D12 DXR 1.1 Raytracing (%RT%) ^| %MODE% ^| DLSS %DLSS% ^| FG %FG%x
echo Output size: %WIDTH%x%HEIGHT% ^(0 = automatic interactive dimension^)
echo Render FPS cap: %FPS% ^(0 = uncapped^) ^| peak %PEAK% nits ^| %CAMERA% ^| %LIGHTING%
echo Press X to cycle RT presets (OFF / High / PT), G for GPU profiler, Escape to exit.
if not exist "dxgi.dll" echo [INFO] No ReShade dxgi.dll: running host without shader instrumentation.
BenchmarkHost12.exe --mode "%MODE%" --width "%WIDTH%" --height "%HEIGHT%" --fps "%FPS%" --camera "%CAMERA%" --lighting "%LIGHTING%" --peak-nits "%PEAK%" --dlss "%DLSS%" --framegen "%FG%" --rt "%RT%" %MFG_ARG%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo [ERROR] BenchmarkHost12 exited with code %RC%. Review the console and ReShade.log if installed.
    pause
)
exit /b %RC%
