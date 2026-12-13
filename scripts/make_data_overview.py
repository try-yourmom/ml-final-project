from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_missing.config import load_config
from ecg_missing.data import load_processed_dataset
from ecg_missing.missing import impute_missing, inject_missing

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Create data overview figures")
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    processed = Path(config["paths"]["processed_data"])
    artifacts = Path(config["paths"]["artifacts"])
    figure_dir = artifacts / "figures"
    table_dir = artifacts / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(processed / "labels.csv", dtype={"record_id": str})
    with (processed / "split.json").open("r", encoding="utf-8") as handle:
        split_data = json.load(handle)["splits"]
    split_by_record = {
        record: split for split, records in split_data.items() for record in records
    }
    labels["split"] = labels["record_id"].map(split_by_record)

    split_order = ["train", "validation", "test"]
    split_labels = {"train": "训练集", "validation": "验证集", "test": "测试集"}
    counts = (
        labels.groupby(["split", "aami"], observed=True)
        .size()
        .reset_index(name="count")
    )
    counts["split_cn"] = counts["split"].map(split_labels)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(
        data=counts,
        x="split_cn",
        y="count",
        hue="aami",
        order=[split_labels[s] for s in split_order],
        ax=axes[0],
    )
    axes[0].set_title("各数据划分的 AAMI 类别分布")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("心拍数")
    axes[0].legend(title="AAMI 类别")

    binary = labels.copy()
    binary["标签"] = binary["y_binary"].map({0: "正常", 1: "异常"})
    binary_counts = (
        binary.groupby(["split", "标签"], observed=True)
        .size()
        .reset_index(name="count")
    )
    binary_counts["split_cn"] = binary_counts["split"].map(split_labels)
    sns.barplot(
        data=binary_counts,
        x="split_cn",
        y="count",
        hue="标签",
        order=[split_labels[s] for s in split_order],
        ax=axes[1],
    )
    axes[1].set_title("各数据划分的二分类分布")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("心拍数")
    fig.tight_layout()
    overview_path = figure_dir / "dataset_distribution.png"
    fig.savefig(overview_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    signals, binary_targets, _, metadata = load_processed_dataset(processed, "test")
    normal_index = int(np.flatnonzero(binary_targets == 0)[0])
    abnormal_index = int(np.flatnonzero(binary_targets == 1)[0])
    time_axis = (np.arange(signals.shape[1]) - signals.shape[1] / 2) / float(
        config["dataset"]["sampling_rate"]
    )

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, index, title in [
        (axes[0], normal_index, "正常心拍示例"),
        (axes[1], abnormal_index, "异常心拍示例"),
    ]:
        ax.plot(time_axis, signals[index], color="#2f6f9f", linewidth=1.3)
        ax.set_ylabel("幅值")
        ax.set_title(f"{title}（记录 {metadata.loc[index, 'record_id']}）")
    masked, mask = inject_missing(signals[abnormal_index], 0.4, "middle")
    linear = impute_missing(masked, mask, "linear")[0]
    axes[2].plot(
        time_axis,
        signals[abnormal_index],
        color="#b8b8b8",
        linewidth=1.2,
        label="完整信号",
    )
    axes[2].plot(
        time_axis,
        linear,
        color="#d55e00",
        linewidth=1.5,
        label="40% 中间缺失 + 线性插值",
    )
    axes[2].fill_between(
        time_axis,
        float(np.nanmin(signals[abnormal_index])),
        float(np.nanmax(signals[abnormal_index])),
        where=mask,
        color="#f0b27a",
        alpha=0.25,
        label="缺失区间",
    )
    axes[2].set_title("连续缺失与线性插值示意")
    axes[2].set_xlabel("相对 R 峰时间（秒）")
    axes[2].set_ylabel("幅值")
    axes[2].legend(loc="upper right")
    fig.tight_layout()
    example_path = figure_dir / "signal_missing_example.png"
    fig.savefig(example_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = (
        labels.groupby(["split", "aami"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(split_order)
    )
    summary.to_csv(table_dir / "dataset_class_distribution.csv", encoding="utf-8")
    print(f"Saved figure: {overview_path}")
    print(f"Saved figure: {example_path}")
    print(summary)


if __name__ == "__main__":
    main()
