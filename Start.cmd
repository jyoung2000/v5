@echo off
title ClipAI Reframer
cd /d "%~dp0"

echo ClipAI Reframer - Starting...
echo.

set PYTHON=
where python >nul 2>&1 && set PYTHON=python
if not defined PYTHON (where python3 >nul 2>&1 && set PYTHON=python3)
if not defined PYTHON (
    echo Python not found. Install from https://www.python.org/downloads/
    pause
    exit /b 1
)

%PYTHON% --version
echo.

%PYTHON% "%~dp0install.py"

echo.
echo Exited with code %ERRORLEVEL%
pause
