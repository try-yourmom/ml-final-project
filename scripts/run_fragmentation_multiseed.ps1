param(
    [string]$Python = "D:\机器学习期末登台\envs\ml\Scripts\python.exe",
    [string]$Config = "configs\base.yaml",
    [int[]]$Seeds = @(42, 123, 2026),
    [string[]]$Models = @("cnn1d", "bilstm")
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Artifacts = "D:\机器学习期末登台\experiments\artifacts"

foreach ($Model in $Models) {
    foreach ($Seed in $Seeds) {
        $RunName = "${Model}_binary_seed${Seed}"
        $Checkpoint = Join-Path $Artifacts "models\$RunName.pt"
        $Metrics = Join-Path $Artifacts "tables\${RunName}_fragmentation_metrics.csv"
        $Predictions = Join-Path $Artifacts "tables\${RunName}_fragmentation_predictions.npz"
        Write-Host "`n===== $RunName fragmentation =====" -ForegroundColor Cyan
        if (-not (Test-Path -LiteralPath $Checkpoint)) { throw "Missing checkpoint: $Checkpoint" }
        if (-not (Test-Path -LiteralPath $Metrics) -or -not (Test-Path -LiteralPath $Predictions)) {
            & $Python -u scripts\run_fragmentation_experiment.py --config $Config --checkpoint $Checkpoint --name $RunName
        } else {
            Write-Host "Reusing fragmentation results: $Metrics"
        }
    }
}

Write-Host "`nFragmentation experiments complete." -ForegroundColor Green