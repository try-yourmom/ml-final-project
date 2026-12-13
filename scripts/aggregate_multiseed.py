from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MODEL_LABELS = {"cnn1d": "1D-CNN", "bilstm": "BiLSTM"}
POSITION_LABELS = {"start": "开头", "middle": "中间", "end": "结尾"}
IMPUTATION_LABELS = {"mean": "均值填充", "linear": "线性插值"}


def failure_ratio(
    frame: pd.DataFrame, metric: str, threshold_pp: float = 10.0
) -> float | None:
    ordered = frame.sort_values("ratio").reset_index(drop=True)
    baseline = float(ordered.loc[ordered["ratio"] == 0.0, metric].iloc[0])
    ordered["drop_pp"] = (baseline - ordered[metric]) * 100.0
    candidates = ordered[ordered["ratio"] > 0.0].reset_index(drop=True)
    for index in range(len(candidates) - 1):
        current = float(candidates.loc[index, "drop_pp"])
        following = float(candidates.loc[index + 1, "drop_pp"])
        if current >= threshold_pp and following >= threshold_pp:
            return float(candidates.loc[index, "ratio"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate multi-seed robustness experiments"
    )
    parser.add_argument("--tables", required=True)
    parser.add_argument("--figures", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()
    if args.output_prefix is None:
        args.output_prefix = f"multiseed_{args.task}"

    tables = Path(args.tables)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    frames = []
    for model_name, model_label in MODEL_LABELS.items():
        for seed in args.seeds:
            path = tables / f"{model_name}_{args.task}_seed{seed}_missing_metrics.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            frame["model_name"] = model_name
            frame["model"] = model_label
            frame["seed"] = seed
            frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)

    group_columns = ["model_name", "model", "ratio", "position", "imputation"]
    summary = (
        combined.groupby(group_columns, as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            accuracy_min=("accuracy", "min"),
            accuracy_max=("accuracy", "max"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            macro_f1_min=("macro_f1", "min"),
            macro_f1_max=("macro_f1", "max"),
            n_seeds=("seed", "nunique"),
        )
        .sort_values(group_columns)
    )
    summary_path = tables / f"{args.output_prefix}_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    clean = summary[summary["ratio"] == 0.0].drop_duplicates(["model_name", "model"])
    clean_summary = clean[
        [
            "model",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "n_seeds",
        ]
    ]
    clean_path = tables / f"{args.output_prefix}_clean_summary.csv"
    clean_summary.to_csv(clean_path, index=False, encoding="utf-8")

    failure_rows = []
    for (model_name, model, imputation, position), group in summary.groupby(
        ["model_name", "model", "imputation", "position"]
    ):
        failure_rows.append(
            {
                "model": model,
                "imputation": imputation,
                "position": position,
                "baseline_accuracy_mean": float(
                    group.loc[group["ratio"] == 0.0, "accuracy_mean"].iloc[0]
                ),
                "baseline_macro_f1_mean": float(
                    group.loc[group["ratio"] == 0.0, "macro_f1_mean"].iloc[0]
                ),
                "accuracy_failure_ratio": failure_ratio(group, "accuracy_mean"),
                "macro_f1_failure_ratio": failure_ratio(group, "macro_f1_mean"),
            }
        )
    failures = pd.DataFrame(failure_rows).sort_values(
        ["imputation", "position", "model"]
    )
    failure_path = tables / f"{args.output_prefix}_failure_thresholds.csv"
    failures.to_csv(failure_path, index=False, encoding="utf-8")

    summary["缺失比例"] = summary["ratio"] * 100.0
    summary["缺失位置"] = summary["position"].map(POSITION_LABELS)
    summary["插补方法"] = summary["imputation"].map(IMPUTATION_LABELS)
    summary["模型 / 插补"] = summary["model"] + " / " + summary["插补方法"]

    for metric in ("accuracy", "macro_f1"):
        mean_col = f"{metric}_mean"
        low_col = f"{metric}_min"
        high_col = f"{metric}_max"
        ylabel = "准确率" if metric == "accuracy" else "宏平均 F1"
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), sharey=True)
        palette = sns.color_palette("tab10", n_colors=4)
        for ax, position in zip(axes, ["start", "middle", "end"]):
            subset = summary[summary["position"] == position]
            for color, ((model, imputation), group) in zip(
                palette,
                subset.groupby(["model", "imputation"], sort=True),
            ):
                group = group.sort_values("ratio")
                label = f"{model} / {IMPUTATION_LABELS[imputation]}"
                ax.plot(
                    group["缺失比例"],
                    group[mean_col],
                    marker="o",
                    linewidth=2.4,
                    color=color,
                    label=label,
                )
                ax.fill_between(
                    group["缺失比例"],
                    group[low_col],
                    group[high_col],
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
            ax.set_title(f"{POSITION_LABELS[position]}缺失")
            ax.set_xlabel("连续缺失比例（%）")
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=8, loc="lower left")
        fig.suptitle(f"三种子均值与种子范围：{ylabel}", fontsize=18)
        fig.tight_layout()
        output = figures / f"{args.output_prefix}_{metric}.png"
        fig.savefig(output, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure: {output}")

    print(f"Saved summary: {summary_path}")
    print(f"Saved clean summary: {clean_path}")
    print(f"Saved failure thresholds: {failure_path}")
    print(clean_summary.to_string(index=False))
    print(failures.to_string(index=False))


if __name__ == "__main__":
    main()
