param([string]$RegressionImage = '')
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
Push-Location -LiteralPath $projectRoot
try {
    $first = Join-Path $projectRoot 'exp_robust_v4'
    $second = Join-Path $projectRoot 'exp_robust_v5'
    if (-not (Test-Path -LiteralPath (Join-Path $first 'manifest.csv.gz'))) {
        throw 'Prepare the verified expanded manifest with python -m src.public_pairs first.'
    }
    if (-not (Test-Path -LiteralPath $second)) { New-Item -ItemType Directory -Path $second | Out-Null }
    foreach ($name in @('manifest.csv.gz','integrity_report.json','data_summary.json','public_data_summary.json','actor_folds.json')) {
        $source = Join-Path $first $name
        $destination = Join-Path $second $name
        if (Test-Path -LiteralPath $destination) {
            if ((Get-FileHash -LiteralPath $source).Hash -ne (Get-FileHash -LiteralPath $destination).Hash) {
                throw "The two experiments have different protected data: $name"
            }
        } else { Copy-Item -LiteralPath $source -Destination $destination }
    }
    foreach ($run in @(@{Name='exp_robust_v4';Model='convnext_tiny';Seed='42'},@{Name='exp_robust_v5';Model='resnet50';Seed='1337'})) {
        $folder = Join-Path $projectRoot $run.Name
        if (Test-Path -LiteralPath (Join-Path $folder 'training_summary.json')) {
            Write-Output "$($run.Name) is already complete."
            continue
        }
        $arguments = @('-u','-m','src.train_robust','--output-dir',$run.Name,'--model',$run.Model,
            '--seed',$run.Seed,'--max-hours','0.8','--baseline-checkpoint','exp_robust_v3/best_model.pth')
        if (Test-Path -LiteralPath (Join-Path $folder 'last_checkpoint.pth')) { $arguments += '--resume' }
        @{orchestration_pid=$PID;model=$run.Model;seed=$run.Seed;max_hours=0.8} |
            ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'process.json')
        Write-Output "Training $($run.Model) in $($run.Name). Progress is in the app sidebar."
        & $pythonPath @arguments > (Join-Path $folder 'train.stdout.log') 2> (Join-Path $folder 'train.stderr.log')
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath (Join-Path $folder 'train.stderr.log') -Tail 20
            throw "Training failed in $($run.Name). Its recoverable checkpoint was preserved."
        }
        Write-Output "$($run.Name) training and evaluation completed."
    }
    $fusion = Join-Path $projectRoot 'exp_robust_v6'
    if (-not (Test-Path -LiteralPath $fusion)) { New-Item -ItemType Directory -Path $fusion | Out-Null }
    if (-not (Test-Path -LiteralPath (Join-Path $fusion 'training_summary.json'))) {
        Write-Output 'Comparing validation-selected model combinations.'
        & $pythonPath -u -m src.fuse_models --first exp_robust_v4 --second exp_robust_v5 --output-dir exp_robust_v6 > (Join-Path $fusion 'fusion.stdout.log') 2> (Join-Path $fusion 'fusion.stderr.log')
        if ($LASTEXITCODE -ne 0) { throw 'Fusion comparison failed; the active app model was preserved.' }
    }
    $blend = Join-Path $projectRoot 'exp_robust_v7'
    if (-not (Test-Path -LiteralPath $blend)) { New-Item -ItemType Directory -Path $blend | Out-Null }
    if (-not (Test-Path -LiteralPath (Join-Path $blend 'training_summary.json'))) {
        Write-Output 'Comparing the previous and expanded model groups on validation.'
        & $pythonPath -u -m src.combine_previous > (Join-Path $blend 'combine.stdout.log') 2> (Join-Path $blend 'combine.stderr.log')
        if ($LASTEXITCODE -ne 0) { throw 'Previous/new model comparison failed; its source checkpoints were preserved.' }
    }
    Write-Output 'Checking the predeclared overall and per-dataset promotion requirements.'
    & $pythonPath -m src.promote_expanded
    if ($LASTEXITCODE -ne 0) { throw 'Expanded model selection failed.' }
    $reportArguments = @('-m','src.report_expanded')
    if ($RegressionImage) { $reportArguments += @('--sample',$RegressionImage) }
    & $pythonPath @reportArguments
    if ($LASTEXITCODE -ne 0) { throw 'Report generation failed; completed model and evaluation records were preserved.' }
}
finally { Pop-Location }
