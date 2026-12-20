$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Project Python environment missing. Create .venv and install requirements-app.txt first.'
}
Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath -m streamlit run src/app.py @args
}
finally {
    Pop-Location
}
