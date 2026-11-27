$ErrorActionPreference = 'Stop'
$taskRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
Set-Location -LiteralPath $taskRoot
$taskBuild = [System.IO.Path]::GetFullPath((Join-Path $taskRoot 'build'))
$taskDist = [System.IO.Path]::GetFullPath((Join-Path $taskRoot 'dist'))
if (-not $taskBuild.StartsWith($taskRoot + [System.IO.Path]::DirectorySeparatorChar) -or
    -not $taskDist.StartsWith($taskRoot + [System.IO.Path]::DirectorySeparatorChar)) {
    throw 'Build directories must stay inside the workspace.'
}
$env:PYINSTALLER_CONFIG_DIR = Join-Path $taskBuild 'pyinstaller-cache'
$env:PYTHONUTF8 = '1'
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
& $taskPython (Join-Path $taskRoot 'tools\make_icon.py')
if ($LASTEXITCODE -ne 0) { throw 'Icon generation failed.' }
& $taskPython -m PyInstaller --noconfirm --clean --windowed --name ThinSectionWorkbench `
    --distpath $taskDist --workpath $taskBuild --specpath $taskBuild `
    --icon (Join-Path $taskRoot 'assets\workbench.ico') `
    --add-data ((Join-Path $taskRoot 'assets') + ';assets') `
    --exclude-module tkinter --exclude-module scipy --exclude-module matplotlib `
    --exclude-module pandas --exclude-module IPython --exclude-module pytest `
    (Join-Path $taskRoot 'run_workbench.py')
if ($LASTEXITCODE -ne 0) { throw 'Executable build failed.' }
Write-Host ('Built: ' + (Join-Path $taskDist 'ThinSectionWorkbench\ThinSectionWorkbench.exe'))
