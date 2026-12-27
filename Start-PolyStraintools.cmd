@echo off
setlocal
call "%~dp0scripts\launch.cmd" polystrain
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [CompPost] PolyStraintools failed to start or exited with error code %RC%.
    if not defined COMPPOST_NO_PAUSE pause
)
exit /b %RC%
