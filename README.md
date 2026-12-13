# 机器学习结课作业：连续片段缺失下的心电时序分类鲁棒性

本项目研究心电时序分类模型在**连续信号片段缺失**条件下的性能退化规律，比较不同时序模型、插补方法、缺失长度和缺失位置对诊断性能的影响。

项目使用 MIT-BIH 心律失常数据集，以 R 峰为中心截取 2 秒 MLII 导联心电片段，模拟电极脱落或信号中断造成的连续缺失，并完成模型训练、缺失鲁棒性评估、患者级 bootstrap 和扩展实验。项目仅用于课程学习与研究，不用于临床诊断。

## 实验内容

- 数据：MIT-BIH Arrhythmia Database，MLII 导联，2 秒心拍窗口。
- 划分：DS1/DS2 患者独立划分，避免同一患者数据泄漏。
- 任务：正常/异常二分类和 AAMI 四分类。
- 模型：1D-CNN、BiLSTM。
- 插补：均值填充、线性插值。
- 缺失长度：5%、10%、20%、40%、60%，另含 80% 压力测试。
- 缺失位置：开头、中间、结尾。
- 统计：多随机种子运行、均值与标准差、患者级 bootstrap 置信区间。
- 扩展：随机连续缺失增强训练、单段长缺失与多段短缺失对比。

## 项目结构

```text
.
├─ configs/                 实验配置
├─ scripts/                 数据下载、训练、评估和汇总脚本
├─ src/ecg_missing/         核心 Python 包
│  ├─ models/               1D-CNN 与 BiLSTM
│  ├─ augmentation.py       连续缺失增强
│  ├─ bootstrap.py          患者级 bootstrap
│  ├─ data.py               MIT-BIH 读取与切窗
│  ├─ evaluation.py         缺失实验评估
│  ├─ missing.py            单段/多段缺失生成与插补
│  └─ training.py           训练与验证
└─ tests/                   单元测试
```

## 环境要求

- Python 3.10 或更高版本
- PyTorch
- GPU 可选；没有 GPU 时 PyTorch 会自动使用 CPU

推荐先安装适合本机 CUDA 版本的 PyTorch，安装命令参考：

<https://pytorch.org/get-started/locally/>

然后安装其余依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Linux/macOS 激活虚拟环境：

```bash
source .venv/bin/activate
```

## 数据下载

MIT-BIH 原始数据不包含在本仓库中。运行以下命令下载到配置目录：

```powershell
python scripts/download_mitdb.py --config configs/base.yaml
```

默认下载位置为 `data/raw/mitdb`，随后生成 R 峰切窗数据：

```powershell
python scripts/prepare_data.py --config configs/base.yaml
```

处理结果默认写入 `data/processed/mitbih`。

数据来源：MIT-BIH Arrhythmia Database  
<https://physionet.org/content/mitdb/1.0.0/>

## 训练模型

二分类 1D-CNN：

```powershell
python scripts/train_model.py --config configs/base.yaml --model cnn1d --task binary --seed 42 --run-name cnn1d_binary_seed42
```

二分类 BiLSTM：

```powershell
python scripts/train_model.py --config configs/base.yaml --model bilstm --task binary --seed 42 --run-name bilstm_binary_seed42
```

四分类 1D-CNN：

```powershell
python scripts/train_model.py --config configs/base.yaml --model cnn1d --task multiclass --seed 42 --run-name cnn1d_multiclass_seed42
```

模型、日志和图表默认保存在 `experiments/`，该目录不会提交到 Git。

## 缺失鲁棒性评估

```powershell
python scripts/run_missing_experiment.py --config configs/base.yaml --checkpoint experiments/artifacts/models/cnn1d_binary_seed42.pt --name cnn1d_binary_seed42
```

患者级 bootstrap：

```powershell
python scripts/run_bootstrap.py --predictions experiments/artifacts/tables/cnn1d_binary_seed42_predictions.npz --metrics experiments/artifacts/tables/cnn1d_binary_seed42_missing_metrics.csv --output experiments/artifacts/tables/cnn1d_binary_seed42_bootstrap.csv --n-bootstrap 1000
```

## 批量实验

Windows PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_multiseed.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_augmentation_multiseed.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_fragmentation_multiseed.ps1
```

汇总脚本：

```powershell
python scripts/aggregate_multiseed.py --tables experiments/artifacts/tables --figures experiments/artifacts/figures
python scripts/compare_augmentation.py --tables experiments/artifacts/tables --figures experiments/artifacts/figures
python scripts/aggregate_fragmentation.py --tables experiments/artifacts/tables --figures experiments/artifacts/figures
```

最终混淆矩阵、分类别召回率、AUC 和典型错误案例：

```powershell
python scripts/final_analysis.py --config configs/base.yaml
```

## 配置说明

所有实验参数位于 `configs/base.yaml`，包括数据路径、患者划分、训练参数、缺失协议、缺失增强和多段缺失实验参数。默认路径均为仓库内的相对路径，请从仓库根目录运行脚本。

## 可复现性

- 所有随机种子显式配置。
- 患者级数据划分固定。
- 测试集不参与训练或调参。
- 每个缺失条件保存逐样本预测。
- bootstrap 以患者记录为重采样单位。
- 实验结果可通过脚本重新生成。

## 数据与代码说明

本仓库不包含 MIT-BIH 原始数据、处理后数据、训练模型、实验图片、结果表、课程 PDF/DOCX 或报告文件。这些都是可重新生成的实验产物，因此默认不纳入版本控制。

## 测试

```powershell
python -m pytest -q tests
```