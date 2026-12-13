from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MODELS = {"cnn1d": "1D-CNN", "bilstm": "BiLSTM"}
IMPUTATIONS = {"mean": "均值填充", "linear": "线性插值"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate fragmented-missing experiments"
    )
    parser.add_argument("--tables", required=True)
    parser.add_argument("--figures", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--output-prefix", default="fragmentation_multiseed")
    args = parser.parse_args()

    tables = Path(args.tables)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    frames = []
    for model_name, model_label in MODELS.items():
        for seed in args.seeds:
            path = tables / f"{model_name}_binary_seed{seed}_fragmentation_metrics.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            frame["model_name"] = model_name
            frame["model"] = model_label
            frame["seed"] = seed
            frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)

    grouping = ["model_name", "model", "ratio", "num_segments", "imputation"]
    summary = (
        combined.groupby(grouping, as_index=False)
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
        .sort_values(grouping)
    )
    summary.to_csv(
        tables / f"{args.output_prefix}_summary.csv", index=False, encoding="utf-8"
    )

    delta_rows = []
    for (model_name, model, ratio, imputation), group in summary.groupby(
        ["model_name", "model", "ratio", "imputation"]
    ):
        single = group[group["num_segments"] == 1]
        if single.empty:
            continue
        single_accuracy = float(single["accuracy_mean"].iloc[0])
        single_f1 = float(single["macro_f1_mean"].iloc[0])
        for _, row in group.iterrows():
            delta_rows.append(
                {
                    "model": model,
                    "ratio": ratio,
                    "imputation": imputation,
                    "num_segments": int(row["num_segments"]),
                    "accuracy_delta_vs_single": float(
                        row["accuracy_mean"] - single_accuracy
                    ),
                    "macro_f1_delta_vs_single": float(row["macro_f1_mean"] - single_f1),
                }
            )
    deltas = pd.DataFrame(delta_rows).sort_values(
        ["model", "imputation", "ratio", "num_segments"]
    )
    deltas.to_csv(
        tables / f"{args.output_prefix}_delta_vs_single.csv",
        index=False,
        encoding="utf-8",
    )

    summary["缺失比例"] = summary["ratio"] * 100.0
    summary["插补方法"] = summary["imputation"].map(IMPUTATIONS)
    for metric in ("accuracy", "macro_f1"):
        mean_col = f"{metric}_mean"
        low_col = f"{metric}_min"
        high_col = f"{metric}_max"
        ylabel = "准确率" if metric == "accuracy" else "宏平均 F1"
        for imputation in ("mean", "linear"):
            fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=True)
            palette = sns.color_palette("tab10", n_colors=2)
            for ax, ratio in zip(axes, sorted(summary["ratio"].unique())):
                subset = summary[
                    (summary["ratio"] == ratio) & (summary["imputation"] == imputation)
                ]
                for color, (model, group) in zip(
                    palette, subset.groupby("model", sort=True)
                ):
                    group = group.sort_values("num_segments")
                    ax.plot(
                        group["num_segments"],
                        group[mean_col],
                        marker="o",
                        linewidth=2.5,
                        color=color,
                        label=model,
                    )
                    ax.fill_between(
                        group["num_segments"],
                        group[low_col],
                        group[high_col],
                        color=color,
                        alpha=0.12,
                        linewidth=0,
                    )
                ax.set_title(f"总缺失比例 {ratio * 100:.0f}%")
                ax.set_xlabel("连续缺失段数")
                ax.set_ylabel(ylabel)
                ax.set_xticks(sorted(summary["num_segments"].unique()))
                ax.set_ylim(0, 1.0)
                ax.legend(fontsize=9)
            fig.suptitle(
                f"{IMPUTATIONS[imputation]}：单段长缺失与多段短缺失对比（{ylabel}）",
                fontsize=18,
            )
            fig.tight_layout()
            output = figures / f"{args.output_prefix}_{metric}_{imputation}.png"
            fig.savefig(output, dpi=220, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved figure: {output}")

    best_rows = []
    for (model, ratio, imputation), group in summary.groupby(
        ["model", "ratio", "imputation"]
    ):
        best = group.loc[group["macro_f1_mean"].idxmax()]
        best_rows.append(
            {
                "model": model,
                "ratio": ratio,
                "imputation": imputation,
                "best_num_segments": int(best["num_segments"]),
                "best_macro_f1": float(best["macro_f1_mean"]),
            }
        )
    best = pd.DataFrame(best_rows).sort_values(["model", "imputation", "ratio"])
    best.to_csv(
        tables / f"{args.output_prefix}_best_segments.csv",
        index=False,
        encoding="utf-8",
    )

    overall = (
        summary.groupby(["model", "num_segments", "imputation"], as_index=False)
        .agg(
            accuracy_mean=("accuracy_mean", "mean"),
            macro_f1_mean=("macro_f1_mean", "mean"),
            macro_f1_min=("macro_f1_mean", "min"),
            macro_f1_max=("macro_f1_mean", "max"),
        )
        .sort_values(["model", "imputation", "num_segments"])
    )
    overall.to_csv(
        tables / f"{args.output_prefix}_overall.csv", index=False, encoding="utf-8"
    )

    print(deltas[deltas["num_segments"].isin([2, 4, 8])].to_string(index=False))
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
