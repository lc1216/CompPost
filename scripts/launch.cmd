@echo off
rem CompPost shared launcher: find a Python that can import the selected tool, then run its main.py.
rem Keep this file in scripts\ : ROOT is resolved as its parent folder.
setlocal EnableExtensions
for %%I in ("%~dp0..") do set "ROOT=%%~fI"

set "TOOL=%~1"
if not defined TOOL (
    echo [CompPost] Usage: Start-CompPost.cmd ^<aimd^|traj^|chgcar^|pdos^|hoptrack^|polystrain^|settings^>
    exit /b 2
)

set "TOOL_NAME="
set "TOOL_PKG="
set "TOOL_CLASS="
set "TOOL_SCRIPT="
if /i "%TOOL%"=="aimd" (
    set "TOOL_NAME=AIMDtools"
    set "TOOL_PKG=AIMDtools"
    set "TOOL_CLASS=AIMDMainWidget"
    set "TOOL_SCRIPT=AIMDtools\main.py"
)
if /i "%TOOL%"=="traj" (
    set "TOOL_NAME=Trajtools"
    set "TOOL_PKG=Trajtools"
    set "TOOL_CLASS=TrajExtractWidget"
    set "TOOL_SCRIPT=Trajtools\main.py"
)
if /i "%TOOL%"=="chgcar" (
    set "TOOL_NAME=Chgcartools"
    set "TOOL_PKG=Chgcartools"
    set "TOOL_CLASS=ChgcarMainWidget"
    set "TOOL_SCRIPT=Chgcartools\main.py"
)
if /i "%TOOL%"=="pdos" (
    set "TOOL_NAME=PDOStools"
    set "TOOL_PKG=PDOStools"
    set "TOOL_CLASS=PDOSMainWidget"
    set "TOOL_SCRIPT=PDOStools\main.py"
)
if /i "%TOOL%"=="hoptrack" (
    set "TOOL_NAME=HopTracktools"
    set "TOOL_PKG=HopTracktools"
    set "TOOL_CLASS=HopTrackMainWidget"
    set "TOOL_SCRIPT=HopTracktools\main.py"
)
if /i "%TOOL%"=="polystrain" (
    set "TOOL_NAME=PolyStraintools"
    set "TOOL_PKG=PolyStraintools"
    set "TOOL_CLASS=PolyStrainMainWidget"
    set "TOOL_SCRIPT=PolyStraintools\main.py"
)
if /i "%TOOL%"=="settings" (
    set "TOOL_NAME=Settingstools"
    set "TOOL_PKG=Settingstools"
    set "TOOL_CLASS=SettingsMainWidget"
    set "TOOL_SCRIPT=Settingstools\main.py"
)
if not defined TOOL_NAME (
    echo [CompPost] Unknown tool: "%TOOL%"
    echo [CompPost] Valid tools: aimd, traj, chgcar, pdos, hoptrack, polystrain, settings
    exit /b 2
)

set "PROBE=import sys; sys.path.insert(0, r'%ROOT%'); from %TOOL_PKG%.view import %TOOL_CLASS%"

set "PY_CMD="
set "PY_ARGS="

rem 1) explicit override: set COMPPOST_PYTHON=C:\path\to\python.exe
if defined COMPPOST_PYTHON call :try_path "%COMPPOST_PYTHON%"
if not defined PY_CMD if defined COMPPOST_PYTHON echo [CompPost] Warning: COMPPOST_PYTHON cannot import %TOOL_NAME%; trying auto-detection.
if defined PY_CMD goto :run

rem 2) project-local interpreters (venv / bundled runtime)
call :try_path "%ROOT%\.venv\Scripts\python.exe"
if defined PY_CMD goto :run
call :try_path "%ROOT%\venv\Scripts\python.exe"
if defined PY_CMD goto :run
call :try_path "%ROOT%\runtime\python.exe"
if defined PY_CMD goto :run

rem 3) conda env (default name "ml"; override with COMPPOST_CONDA_ENV)
set "CENV=%COMPPOST_CONDA_ENV%"
if not defined CENV set "CENV=ml"
call :try_conda_root "D:\anaconda"
if defined PY_CMD goto :run
call :try_conda_root "%USERPROFILE%\anaconda3"
if defined PY_CMD goto :run
call :try_conda_root "%USERPROFILE%\miniconda3"
if defined PY_CMD goto :run
call :try_conda_root "%LOCALAPPDATA%\anaconda3"
if defined PY_CMD goto :run
call :try_conda_root "%LOCALAPPDATA%\miniconda3"
if defined PY_CMD goto :run
call :try_conda_root "C:\ProgramData\anaconda3"
if defined PY_CMD goto :run
call :try_conda_root "C:\ProgramData\miniconda3"
if defined PY_CMD goto :run
call :try_conda_root "C:\anaconda3"
if defined PY_CMD goto :run

rem 4) currently active conda environment
if defined CONDA_PREFIX call :try_path "%CONDA_PREFIX%\python.exe"
if defined PY_CMD goto :run

rem 5) py launcher / python on PATH (only if it can import the selected tool)
call :try_py_launcher
if defined PY_CMD goto :run
for /f "delims=" %%P in ('where python 2^>nul') do (
    if not defined PY_CMD call :try_path "%%~P"
)
if defined PY_CMD goto :run

echo [CompPost] No usable Python environment found for %TOOL_NAME%.
echo.
echo   Install dependencies:
echo     python -m pip install -e "%ROOT%"
echo   or point COMPPOST_PYTHON at a working interpreter, e.g.:
echo     set COMPPOST_PYTHON=D:\anaconda\envs\ml\python.exe
echo   (conda environments are searched for name "%CENV%"; override with COMPPOST_CONDA_ENV)
exit /b 1

:run
if not defined COMPPOST_DRY_RUN goto :launch
echo [CompPost] Tool: %TOOL_NAME%
echo [CompPost] Python: "%PY_CMD%" %PY_ARGS%
echo [CompPost] Entry: "%ROOT%\%TOOL_SCRIPT%"
exit /b 0

:launch
pushd "%ROOT%"
"%PY_CMD%" %PY_ARGS% "%ROOT%\%TOOL_SCRIPT%"
set "RC=%errorlevel%"
popd
exit /b %RC%

:try_conda_root
if not defined PY_CMD call :try_path "%~1\envs\%CENV%\python.exe"
exit /b 0

:try_py_launcher
where py >nul 2>nul
if errorlevel 1 exit /b 0
py -3 -c "%PROBE%" >nul 2>nul
set "PROBE_RC=%errorlevel%"
if not "%PROBE_RC%"=="0" exit /b 0
set "PY_CMD=py"
set "PY_ARGS=-3"
exit /b 0

:try_path
if defined PY_CMD exit /b 0
set "CAND=%~1"
if not defined CAND exit /b 0
if not exist "%CAND%" exit /b 0
"%CAND%" -c "%PROBE%" >nul 2>nul
set "PROBE_RC=%errorlevel%"
if not "%PROBE_RC%"=="0" exit /b 0
set "PY_CMD=%CAND%"
set "PY_ARGS="
exit /b 0
