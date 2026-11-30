@echo off
setlocal

cd /d "%~dp0"

if not exist "dxgi.dll" (
    echo [ERROR] ReShade dxgi.dll not found in this folder!
    echo Please copy 64-bit ReShade dxgi.dll ^(FULL ADD-ON SUPPORT build from reshade.me^)
    echo into: %~dp0
    echo Then re-run run_bench.bat.
    pause
    exit /b 1
)

if not exist "Shaders\EOTF_Boost_X36.fx" (
    echo [ERROR] Shaders\EOTF_Boost_X36.fx not found!
    echo Please copy the EOTF_Boost_X36.fx you want to test into: %~dp0Shaders\
    pause
    exit /b 1
)

set MODE=pq
set WIDTH=3440
set HEIGHT=1440
set FPS=120
set CAMERA=static
set LIGHTING=daylight
set PEAK_NITS=1300

if not "%~1"=="" set MODE=%~1
if not "%~2"=="" set WIDTH=%~2
if not "%~3"=="" set HEIGHT=%~3
if not "%~4"=="" set FPS=%~4
if not "%~5"=="" set CAMERA=%~5
if not "%~6"=="" set LIGHTING=%~6
rem Support legacy quality tokens without changing the peak position for old scripts.
if /I "%~7"=="high" goto legacy_quality
if /I "%~7"=="medium" goto legacy_quality
if /I "%~7"=="med" goto legacy_quality
if /I "%~7"=="low" goto legacy_quality
if not "%~7"=="" set "PEAK_NITS=%~7"
goto quality_done
:legacy_quality
if not "%~8"=="" set "PEAK_NITS=%~8"
:quality_done

echo ===================================================================
echo  QD-OLED EOTF Boost 3D HDR Landscape Shader Benchmark
echo  Shader:     Shaders\EOTF_Boost_X36.fx
echo  Mode:       %MODE%  ^(pq ^| scrgb ^| sdr^)
echo  Resolution: %WIDTH%x%HEIGHT% @ %FPS% FPS
echo  HDR peak:   %PEAK_NITS% nits
echo  Scene:      camera=%CAMERA%  lighting=%LIGHTING%  quality=high (fixed)
echo  Press ESC in the test window at any time to abort.
echo ===================================================================
echo.

del /Q "results.txt" 2>nul
del /Q "bench_done.flag" 2>nul

BenchmarkHost.exe --bench --mode %MODE% --width %WIDTH% --height %HEIGHT% --fps %FPS% --camera %CAMERA% --lighting %LIGHTING% --peak-nits "%PEAK_NITS%" --done-file bench_done.flag --timeout 240
if errorlevel 1 (
    echo.
    echo [ERROR] Benchmark aborted or failed. Check ReShade.log for details.
    pause
    exit /b 1
)

echo.
if exist "results.txt" (
    echo ====================== RESULTS ^(results.txt^) ======================
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Import-Csv -Delimiter ([char]9) .\results.txt | Format-Table case,status,color_space,timer,samples,median_ms,mean_ms,p95_ms -AutoSize"
    echo ===================================================================
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Set-Clipboard -Value ([System.IO.File]::ReadAllText((Join-Path (Get-Location).Path 'results.txt'))) -ErrorAction Stop; exit 0 } catch { Write-Warning $_.Exception.Message; exit 1 }"
    if errorlevel 1 (
        echo [WARNING] Clipboard copy failed. Results are still saved in results.txt.
    ) else (
        echo Results copied to clipboard in original tab-delimited format. Paste directly into Excel.
    )
)
pause
exit /b 0
