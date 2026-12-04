@echo off
rem DLSS Quality + 2x FG. Optional arguments: fps camera width height peak_nits lighting mode
call "%~dp0run_d3d12.bat" quality 2 %*
exit /b %ERRORLEVEL%
