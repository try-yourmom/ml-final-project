param(
    [string]$Python = "D:\机器学习期末登台\envs\ml\Scripts\python.exe",
    [string]$Config = "configs\base.yaml",
    [int[]]$Seeds = @(42, 123, 2026),
    [string[]]$Models = @("cnn1d", "bilstm"),
    [string]$Task = "binary",
    [int]$BootstrapRuns = 1000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Artifacts = "D:\机器学习期末登台\experiments\artifacts"

foreach ($Model in $Models) {
    foreach ($Seed in $Seeds) {
        $RunName = "${Model}_${Task}_seed${Seed}_aug"
        $Checkpoint = Join-Path $Artifacts "models\$RunName.pt"
        $Metrics = Join-Path $Artifacts "tables\${RunName}_missing_metrics.csv"
        $Predictions = Join-Path $Artifacts "tables\${RunName}_predictions.npz"
        $Bootstrap = Join-Path $Artifacts "tables\${RunName}_bootstrap.csv"

        Write-Host "`n===== $RunName =====" -ForegroundColor Cyan
        if (-not (Test-Path -LiteralPath $Checkpoint)) {
            & $Python -u scripts\train_model.py --config $Config --model $Model --task $Task --run-name $RunName --seed $Seed --augment
            if (-not (Test-Path -LiteralPath $Checkpoint)) { throw "Training did not produce $Checkpoint" }
        } else {
            Write-Host "Reusing checkpoint: $Checkpoint"
        }

        if (-not (Test-Path -LiteralPath $Metrics) -or -not (Test-Path -LiteralPath $Predictions)) {
            & $Python -u scripts\run_missing_experiment.py --config $Config --checkpoint $Checkpoint --name $RunName
        } else {
            Write-Host "Reusing missing metrics: $Metrics"
        }

        if (-not (Test-Path -LiteralPath $Bootstrap)) {
            & $Python scripts\run_bootstrap.py --predictions $Predictions --metrics $Metrics --output $Bootstrap --n-bootstrap $BootstrapRuns --seed $Seed
        } else {
            Write-Host "Reusing bootstrap results: $Bootstrap"
        }
    }
}

Write-Host "`nMulti-seed augmentation experiments complete." -ForegroundColor Green