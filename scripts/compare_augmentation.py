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
MODES = {"baseline": "普通训练", "augmented": "缺失增强训练"}
POSITIONS = {"start": "开头", "middle": "中间", "end": "结尾"}
IMPUTATIONS = {"mean": "均值填充", "linear": "线性插值"}


def failure_ratio(
    frame: pd.DataFrame, metric: str, threshold_pp: float = 10.0
) -> float | None:
    ordered = frame.sort_values("ratio").reset_index(drop=True)
    baseline = float(ordered.loc[ordered["ratio"] == 0.0, metric].iloc[0])
    ordered["drop_pp"] = (baseline - ordered[metric]) * 100.0
    candidates = ordered[ordered["ratio"] > 0.0].reset_index(drop=True)
    for index in range(len(candidates) - 1):
        if (
            float(candidates.loc[index, "drop_pp"]) >= threshold_pp
            and float(candidates.loc[index + 1, "drop_pp"]) >= threshold_pp
        ):
            return float(candidates.loc[index, "ratio"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline and missing-augmented training"
    )
    parser.add_argument("--tables", required=True)
    parser.add_argument("--figures", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--output-prefix", default="augmentation_comparison")
    args = parser.parse_args()

    tables = Path(args.tables)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    frames = []
    for model_name, model_label in MODELS.items():
        for mode, suffix in [("baseline", ""), ("augmented", "_aug")]:
            for seed in args.seeds:
                path = (
                    tables
                    / f"{model_name}_binary_seed{seed}{suffix}_missing_metrics.csv"
                )
                if not path.exists():
                    raise FileNotFoundError(path)
                frame = pd.read_csv(path)
                frame["model_name"] = model_name
                frame["model"] = model_label
                frame["mode"] = mode
                frame["seed"] = seed
                frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)

    grouping = ["model_name", "model", "mode", "ratio", "position", "imputation"]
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

    clean = summary[summary["ratio"] == 0.0].drop_duplicates(["model", "mode"])
    clean_summary = clean[
        [
            "model",
            "mode",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
            "n_seeds",
        ]
    ].sort_values(["model", "mode"])
    clean_summary.to_csv(
        tables / f"{args.output_prefix}_clean_summary.csv",
        index=False,
        encoding="utf-8",
    )

    failure_rows = []
    for (model_name, model, mode, imputation, position), group in summary.groupby(
        ["model_name", "model", "mode", "imputation", "position"]
    ):
        failure_rows.append(
            {
                "model": model,
                "mode": mode,
                "imputation": imputation,
                "position": position,
                "accuracy_failure_ratio": failure_ratio(group, "accuracy_mean"),
                "macro_f1_failure_ratio": failure_ratio(group, "macro_f1_mean"),
            }
        )
    failures = pd.DataFrame(failure_rows).sort_values(
        ["model", "mode", "imputation", "position"]
    )
    failures.to_csv(
        tables / f"{args.output_prefix}_failure_thresholds.csv",
        index=False,
        encoding="utf-8",
    )

    effect_rows = []
    for (model, imputation, position), group in summary.groupby(
        ["model", "imputation", "position"]
    ):
        for ratio in (0.2, 0.4, 0.6, 0.8):
            ratio_group = group[group["ratio"] == ratio]
            baseline = ratio_group[ratio_group["mode"] == "baseline"]
            augmented = ratio_group[ratio_group["mode"] == "augmented"]
            if baseline.empty or augmented.empty:
                continue
            effect_rows.append(
                {
                    "model": model,
                    "imputation": imputation,
                    "position": position,
                    "ratio": ratio,
                    "baseline_macro_f1": float(baseline["macro_f1_mean"].iloc[0]),
                    "augmented_macro_f1": float(augmented["macro_f1_mean"].iloc[0]),
                    "macro_f1_delta": float(
                        augmented["macro_f1_mean"].iloc[0]
                        - baseline["macro_f1_mean"].iloc[0]
                    ),
                }
            )
    effects = pd.DataFrame(effect_rows)
    effects.to_csv(
        tables / f"{args.output_prefix}_effects.csv", index=False, encoding="utf-8"
    )

    summary["缺失比例"] = summary["ratio"] * 100.0
    summary["缺失位置"] = summary["position"].map(POSITIONS)
    summary["插补方法"] = summary["imputation"].map(IMPUTATIONS)
    summary["模型 / 训练"] = summary["model"] + " / " + summary["mode"].map(MODES)

    for metric in ("accuracy", "macro_f1"):
        mean_col = f"{metric}_mean"
        low_col = f"{metric}_min"
        high_col = f"{metric}_max"
        ylabel = "准确率" if metric == "accuracy" else "宏平均 F1"
        for imputation in ("mean", "linear"):
            fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), sharey=True)
            palette = sns.color_palette("tab10", n_colors=4)
            for ax, position in zip(axes, ("start", "middle", "end")):
                subset = summary[
                    (summary["position"] == position)
                    & (summary["imputation"] == imputation)
                ]
                for color, ((model, mode), group) in zip(
                    palette,
                    subset.groupby(["model", "mode"], sort=True),
                ):
                    group = group.sort_values("ratio")
                    label = f"{model} / {MODES[mode]}"
                    ax.plot(
                        group["缺失比例"],
                        group[mean_col],
                        marker="o",
                        linewidth=2.2,
                        color=color,
                        label=label,
                    )
                    ax.fill_between(
                        group["缺失比例"],
                        group[low_col],
                        group[high_col],
                        color=color,
                        alpha=0.10,
                        linewidth=0,
                    )
                ax.set_title(f"{POSITIONS[position]}缺失")
                ax.set_xlabel("连续缺失比例（%）")
                ax.set_ylabel(ylabel)
                ax.set_ylim(0, 1.0)
                ax.legend(fontsize=8, loc="lower left")
            fig.suptitle(
                f"{IMPUTATIONS[imputation]}：增强训练前后对比（{ylabel}）", fontsize=18
            )
            fig.tight_layout()
            output = figures / f"{args.output_prefix}_{metric}_{imputation}.png"
            fig.savefig(output, dpi=220, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved figure: {output}")

    print(clean_summary.to_string(index=False))
    print(failures.to_string(index=False))
    print(effects[effects["ratio"].isin([0.4, 0.6])].to_string(index=False))


if __name__ == "__main__":
    main()
