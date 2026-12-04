@echo off
cd /d "%~dp0"
if exist dxgi.dll (
  echo Rename the local ReShade dxgi.dll to ReShade64.dll first.
  pause
  exit /b 1
)
if not exist ReShade64.dll (
  echo Put the matching full-add-on-support ReShade64.dll here.
  pause
  exit /b 1
)
BenchmarkHost12.exe --reshade-native --mode pq --width 3440 --height 1440 --fps 120 --dlss off --framegen 1 --camera static --lighting daylight --no-artifact-stress
if errorlevel 1 pause
