@echo off
rem DLSS Quality; no FG. Optional arguments: fps camera width height peak_nits lighting mode
call "%~dp0run_d3d12.bat" quality 1 %*
exit /b %ERRORLEVEL%
