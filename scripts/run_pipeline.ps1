param(
    [string]$Python = "python",
    [string]$Config = "configs\base.yaml",
    [string]$Model = "cnn1d",
    [string]$Task = "binary",
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

& $Python scripts\download_mitdb.py --config $Config
if ($LASTEXITCODE -ne 0) { throw "Data download failed" }

& $Python scripts\prepare_data.py --config $Config
if ($LASTEXITCODE -ne 0) { throw "Data preparation failed" }

$runName = "${Model}_${Task}_seed${Seed}"
& $Python scripts\train_model.py --config $Config --model $Model --task $Task --seed $Seed --run-name $runName
if ($LASTEXITCODE -ne 0) { throw "Training failed" }

$checkpoint = Join-Path $Root "experiments\artifacts\models\$runName.pt"
& $Python scripts\run_missing_experiment.py --config $Config --checkpoint $checkpoint --name $runName
if ($LASTEXITCODE -ne 0) { throw "Missing experiment failed" }