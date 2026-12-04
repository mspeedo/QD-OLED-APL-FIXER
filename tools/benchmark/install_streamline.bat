@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -File "%~dp0Install-Streamline.ps1"
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo [ERROR] Streamline installation failed. Review the error above.
) else (
    echo Installation complete. Run run_dlss.bat or run_dlss_fg.bat.
)
pause
exit /b %RC%
