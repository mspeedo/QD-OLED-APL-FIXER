@echo off
setlocal
pushd "%~dp0"
rem Explicit default; later user arguments may override it.
BenchmarkHost.exe --reference-test --ssaa-samples 64 --fps 120 %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
popd
exit /b %RC%
