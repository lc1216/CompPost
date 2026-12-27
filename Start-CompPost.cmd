@echo off
setlocal
set "TOOL=%~1"
if not defined TOOL set "TOOL=workspace"
if /i "%TOOL%"=="help" goto :usage
if /i "%TOOL%"=="-h" goto :usage
if /i "%TOOL%"=="--help" goto :usage
call "%~dp0scripts\launch.cmd" "%TOOL%"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [CompPost] Failed to start or exited with error code %RC%.
    echo [CompPost] Usage: Start-CompPost.cmd [workspace^|aimd^|traj^|chgcar^|pdos^|hoptrack^|polystrain^|settings]
    if not defined COMPPOST_NO_PAUSE pause
)
exit /b %RC%

:usage
echo Usage: Start-CompPost.cmd [workspace^|aimd^|traj^|chgcar^|pdos^|hoptrack^|polystrain^|settings]
echo   no argument: open the unified CompPost workspace
exit /b 0
