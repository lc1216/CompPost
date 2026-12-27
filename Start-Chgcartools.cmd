@echo off
setlocal
call "%~dp0scripts\launch.cmd" chgcar
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [CompPost] Chgcartools failed to start or exited with error code %RC%.
    if not defined COMPPOST_NO_PAUSE pause
)
exit /b %RC%
