@echo off
setlocal
cd /d "%~dp0"
if exist "dist\ThinSectionWorkbench\ThinSectionWorkbench.exe" (
    start "" "dist\ThinSectionWorkbench\ThinSectionWorkbench.exe" %*
    exit /b
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -X utf8 "run_workbench.py" %*
    exit /b
)
echo Python environment not found. Run Setup.ps1 first.
pause
