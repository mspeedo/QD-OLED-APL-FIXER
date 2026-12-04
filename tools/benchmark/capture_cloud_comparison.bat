@echo off
setlocal
cd /d "%~dp0"
echo Capturing deterministic PQ frames before ReShade. Existing capture files will be overwritten.
set "W=3440"
set "H=1440"
if not "%~1"=="" set "W=%~1"
if not "%~2"=="" set "H=%~2"
BenchmarkHost.exe --capture-native-frame --width "%W%" --height "%H%" --lighting daylight
if errorlevel 1 goto failed
BenchmarkHost12.exe --capture-native-frame --width "%W%" --height "%H%" --lighting daylight --legacy-cloud-shader
if errorlevel 1 goto failed
BenchmarkHost12.exe --capture-native-frame --width "%W%" --height "%H%" --lighting daylight
if errorlevel 1 goto failed
echo Captures saved: native-d3d11.hdrraw, native-d3d12-legacy.hdrraw, native-d3d12-safe.hdrraw
pause
exit /b 0
:failed
echo Capture failed. Review the error above.
pause
exit /b 1
