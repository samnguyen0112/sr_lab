@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto :failed
)
rem Reinstall when requirements-lock.txt changed since the last run.
fc /b requirements-lock.txt ".venv\.sr-ready" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-lock.txt
  if errorlevel 1 goto :failed
  copy /y requirements-lock.txt ".venv\.sr-ready" >nul
)
echo.
echo Open http://127.0.0.1:7860 in your browser. Ctrl+C to stop.
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo.
echo Start failed. Confirm that Python 3.12 x64 is installed and the py launcher is available.
pause
exit /b 1
