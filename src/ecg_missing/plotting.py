from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
POSITION_LABELS = {"start": "开头", "middle": "中间", "end": "结尾"}
IMPUTATION_LABELS = {"mean": "均值填充", "linear": "线性插值"}


def plot_metric_curves(
    results: pd.DataFrame,
    output_dir: str | Path,
    prefix: str,
    metric: str = "accuracy",
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = results.copy()
    frame = frame[frame["position"].isin(POSITION_LABELS)]
    frame["缺失位置"] = frame["position"].map(POSITION_LABELS)
    frame["插补方法"] = frame["imputation"].map(IMPUTATION_LABELS)
    frame["缺失比例"] = frame["ratio"] * 100.0

    paths: list[Path] = []
    for imputation in sorted(frame["imputation"].unique()):
        subset = frame[frame["imputation"] == imputation]
        path = output_dir / f"{prefix}_{metric}_{imputation}.png"
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.lineplot(
            data=subset,
            x="缺失比例",
            y=metric,
            hue="缺失位置",
            style="缺失位置",
            marker="o",
            linewidth=2.5,
            ax=ax,
        )
        ylabel = "准确率" if metric == "accuracy" else "宏平均 F1"
        ax.set_xlabel("连续缺失比例（%）")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{IMPUTATION_LABELS[imputation]}下的缺失鲁棒性曲线")
        ax.set_ylim(0, 1.02)
        fig.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    combined_path = output_dir / f"{prefix}_{metric}_all.png"
    fig, ax = plt.subplots(figsize=(12, 7))
    combined = frame.copy()
    combined["方法"] = combined["插补方法"] + " / " + combined["缺失位置"]
    sns.lineplot(
        data=combined,
        x="缺失比例",
        y=metric,
        hue="方法",
        marker="o",
        linewidth=2,
        ax=ax,
    )
    ylabel = "准确率" if metric == "accuracy" else "宏平均 F1"
    ax.set_xlabel("连续缺失比例（%）")
    ax.set_ylabel(ylabel)
    ax.set_title("连续片段缺失下的模型性能")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(combined_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(combined_path)
    return paths

