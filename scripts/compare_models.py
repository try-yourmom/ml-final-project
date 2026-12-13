from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

POSITION_LABELS = {"start": "开头", "middle": "中间", "end": "结尾"}
IMPUTATION_LABELS = {"mean": "均值填充", "linear": "线性插值"}
MODEL_LABELS = {"cnn1d_binary_seed42": "1D-CNN", "bilstm_binary_seed42": "BiLSTM"}


def sustained_failure_ratio(
    frame: pd.DataFrame, metric: str, threshold_pp: float = 10.0
) -> float | None:
    ordered = frame.sort_values("ratio").reset_index(drop=True)
    baseline = float(ordered.loc[ordered["ratio"] == 0.0, metric].iloc[0])
    ordered["drop_pp"] = (baseline - ordered[metric]) * 100.0
    candidates = ordered[ordered["ratio"] > 0.0].reset_index(drop=True)
    for index in range(len(candidates)):
        if candidates.loc[index, "drop_pp"] < threshold_pp:
            continue
        if (
            index + 1 < len(candidates)
            and candidates.loc[index + 1, "drop_pp"] >= threshold_pp
        ):
            return float(candidates.loc[index, "ratio"])
    return None


def first_ratio_at_or_above(
    frame: pd.DataFrame, metric: str, threshold_pp: float = 10.0
) -> float | None:
    ordered = frame.sort_values("ratio").reset_index(drop=True)
    baseline = float(ordered.loc[ordered["ratio"] == 0.0, metric].iloc[0])
    for _, row in ordered.iterrows():
        if row["ratio"] > 0 and (baseline - float(row[metric])) * 100.0 >= threshold_pp:
            return float(row["ratio"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare CNN and BiLSTM missing experiments"
    )
    parser.add_argument("--tables", required=True)
    parser.add_argument("--figures", required=True)
    parser.add_argument("--output-prefix", default="binary_model_comparison")
    args = parser.parse_args()

    tables = Path(args.tables)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    frames = []
    for run_name, label in MODEL_LABELS.items():
        path = tables / f"{run_name}_missing_metrics.csv"
        frame = pd.read_csv(path)
        frame["model"] = label
        frame["run_name"] = run_name
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["缺失比例"] = combined["ratio"] * 100.0
    combined["缺失位置"] = combined["position"].map(POSITION_LABELS)
    combined["插补方法"] = combined["imputation"].map(IMPUTATION_LABELS)

    failures = []
    for (run_name, model, imputation, position), group in combined.groupby(
        ["run_name", "model", "imputation", "position"]
    ):
        failures.append(
            {
                "model": model,
                "imputation": imputation,
                "position": position,
                "baseline_accuracy": float(
                    group.loc[group["ratio"] == 0.0, "accuracy"].iloc[0]
                ),
                "baseline_macro_f1": float(
                    group.loc[group["ratio"] == 0.0, "macro_f1"].iloc[0]
                ),
                "accuracy_failure_ratio": sustained_failure_ratio(group, "accuracy"),
                "macro_f1_failure_ratio": sustained_failure_ratio(group, "macro_f1"),
                "accuracy_first_10pp_ratio": first_ratio_at_or_above(group, "accuracy"),
                "macro_f1_first_10pp_ratio": first_ratio_at_or_above(group, "macro_f1"),
            }
        )
    failure_frame = pd.DataFrame(failures).sort_values(
        ["imputation", "position", "model"]
    )
    failure_path = tables / f"{args.output_prefix}_failure_thresholds.csv"
    failure_frame.to_csv(failure_path, index=False, encoding="utf-8")

    for metric in ("accuracy", "macro_f1"):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
        for ax, position in zip(axes, ["start", "middle", "end"]):
            subset = combined[
                (combined["position"] == position)
                & (combined["imputation"].isin(["mean", "linear"]))
            ].copy()
            subset["模型 / 插补"] = subset["model"] + " / " + subset["插补方法"]
            sns.lineplot(
                data=subset,
                x="缺失比例",
                y=metric,
                hue="模型 / 插补",
                style="模型 / 插补",
                marker="o",
                linewidth=2.2,
                ax=ax,
            )
            ax.set_title(f"{POSITION_LABELS[position]}缺失")
            ax.set_xlabel("连续缺失比例（%）")
            ax.set_ylabel("准确率" if metric == "accuracy" else "宏平均 F1")
            ax.set_ylim(0, 1.0)
            ax.legend(fontsize=8)
        fig.suptitle("CNN 与 BiLSTM 的连续缺失鲁棒性对比", fontsize=18)
        fig.tight_layout()
        output = figures / f"{args.output_prefix}_{metric}.png"
        fig.savefig(output, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure: {output}")

    summary = (
        combined[combined["ratio"] == 0.0]
        .groupby(["model", "imputation", "position"], as_index=False)
        .agg(clean_accuracy=("accuracy", "first"), clean_macro_f1=("macro_f1", "first"))
    )
    summary.to_csv(
        tables / f"{args.output_prefix}_clean_summary.csv",
        index=False,
        encoding="utf-8",
    )
    print(f"Saved thresholds: {failure_path}")
    print(failure_frame.to_string(index=False))


if __name__ == "__main__":
    main()
