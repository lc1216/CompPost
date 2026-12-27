@echo off
setlocal
set "TOOL=%~1"
if not defined TOOL goto :menu
if /i "%TOOL%"=="help" goto :menu
if /i "%TOOL%"=="-h" goto :menu
if /i "%TOOL%"=="--help" goto :menu
call "%~dp0scripts\launch.cmd" "%TOOL%"
goto :after_run

:menu
echo.
echo CompPost Suite Pro - Standalone Launchers
echo.
echo   1. AIMDtools        - AIMD Transport
echo   2. Trajtools        - Trajectory ^& Polyhedral Topology
echo   3. Chgcartools      - Charge Density
echo   4. PDOStools        - Projected Density of States
echo   5. HopTracktools    - Dynamic Ion Hopping
echo   6. PolyStraintools  - Dynamic Polyhedral Strain
echo   7. Settingstools    - Settings ^& Themes
echo   q. Quit
echo.
set "CHOICE="
set /p "CHOICE=Select a tool [1-7, q]: "
if /i "%CHOICE%"=="1" set "TOOL=aimd"
if /i "%CHOICE%"=="2" set "TOOL=traj"
if /i "%CHOICE%"=="3" set "TOOL=chgcar"
if /i "%CHOICE%"=="4" set "TOOL=pdos"
if /i "%CHOICE%"=="5" set "TOOL=hoptrack"
if /i "%CHOICE%"=="6" set "TOOL=polystrain"
if /i "%CHOICE%"=="7" set "TOOL=settings"
if /i "%CHOICE%"=="q" exit /b 0
if not defined TOOL goto :bad_choice
call "%~dp0scripts\launch.cmd" "%TOOL%"
goto :after_run

:bad_choice
echo [CompPost] Invalid selection.
if not defined COMPPOST_NO_PAUSE pause
exit /b 2

:after_run
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [CompPost] Failed to start or exited with error code %RC%.
    if not defined COMPPOST_NO_PAUSE pause
)
exit /b %RC%
