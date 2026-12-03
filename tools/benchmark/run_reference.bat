@echo off
pushd "%~dp0"
BenchmarkHost.exe --reference-test --ssaa-samples 64 %*
if errorlevel 1 pause
popd
