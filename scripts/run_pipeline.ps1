param(
    [string]$Python = "D:\机器学习期末登台\envs\ml\Scripts\python.exe",
    [string]$Config = "configs\base.yaml",
    [string]$Model = "cnn1d",
    [string]$Task = "binary"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

& $Python scripts\prepare_data.py --config $Config
if ($LASTEXITCODE -ne 0) { throw "Data preparation failed" }

& $Python scripts\train_model.py --config $Config --model $Model --task $Task
if ($LASTEXITCODE -ne 0) { throw "Training failed" }

$runName = "${Model}_${Task}_seed42"
$checkpoint = "D:\机器学习期末登台\experiments\artifacts\models\$runName.pt"
& $Python scripts\run_missing_experiment.py --config $Config --checkpoint $checkpoint --name $runName
if ($LASTEXITCODE -ne 0) { throw "Missing experiment failed" }
