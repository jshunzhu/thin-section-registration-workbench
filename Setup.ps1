$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    $taskBasePython = Get-Command python -ErrorAction SilentlyContinue
    if ($taskBasePython) {
        & $taskBasePython.Source -m venv (Join-Path $taskRoot '.venv')
    } else {
        & py -3.12 -m venv (Join-Path $taskRoot '.venv')
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment. Install Python 3.12 x64.' }
}
& $taskPython -m pip install -r (Join-Path $taskRoot 'requirements-dev.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $taskPython -c 'from PySide6.QtWidgets import QApplication; import cv2; print("Runtime ready")'
if ($LASTEXITCODE -ne 0) { throw 'Runtime verification failed.' }
Write-Host 'Ready. Double-click StartWorkbench.cmd.'
