@echo off
title ClipAI Reframer
cd /d "%~dp0"

echo.
echo  ClipAI Reframer
echo  ================
echo.

:: Find Python
set PYTHON=
where python >nul 2>&1 && set PYTHON=python
if not defined PYTHON (where python3 >nul 2>&1 && set PYTHON=python3)
if not defined PYTHON (
    echo Python not found. Install from https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

:: Show Python version so failures are easy to diagnose
%PYTHON% --version
if errorlevel 1 (
    echo.
    echo Python found but failed to run. Try reinstalling Python.
    pause
    exit /b 1
)

echo.

:: Run the universal installer. It handles everything: dep check, install,
:: model download, summary, then launch. install.py has internal traps so
:: any failure shows a traceback and waits for Enter rather than closing.
%PYTHON% "%~dp0install.py"

:: Belt and suspenders: even if install.py somehow exits without prompting,
:: pause here so the window stays open.
echo.
echo Exited with code %ERRORLEVEL%
pause
