param(
    [switch]$Resume,
    [double]$MaxHours = 2.5,
    [ValidatePattern('^exp_robust_v[0-9]+$')]
    [string]$Experiment = 'exp_robust_v1',
    [ValidateSet('convnext_tiny', 'resnet50')]
    [string]$Model = 'convnext_tiny',
    [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$processRecord = Join-Path $projectRoot (Join-Path $Experiment 'process.json')
if (Test-Path -LiteralPath $processRecord) {
    $record = Get-Content -LiteralPath $processRecord -Raw | ConvertFrom-Json
    $existingRun = Get-CimInstance Win32_Process -Filter "ProcessId=$($record.launcher_pid)" -ErrorAction SilentlyContinue
    if ($existingRun -and $existingRun.CommandLine -like '*src.train_robust*') {
        throw 'Training is already running. Its progress appears in the detector sidebar.'
    }
}
Push-Location -LiteralPath $projectRoot
try {
    $trainingArguments = @('-u', '-m', 'src.train_robust', '--output-dir', $Experiment, '--model', $Model, '--seed', $Seed.ToString(), '--max-hours', $MaxHours.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    if ($Resume) { $trainingArguments += '--resume' }
    & $pythonPath @trainingArguments
}
finally {
    Pop-Location
}
