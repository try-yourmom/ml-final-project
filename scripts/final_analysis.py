from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_missing.config import ensure_output_dirs, load_config
from ecg_missing.data import load_processed_dataset
from ecg_missing.evaluation import predict_probability_arrays
from ecg_missing.metrics import classification_metrics
from ecg_missing.missing import impute_missing, inject_missing, normalize_signals
from ecg_missing.training import load_checkpoint

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MODELS = {"cnn1d": "1D-CNN", "bilstm": "BiLSTM"}
TASKS = ["binary", "multiclass"]
CLASS_NAMES = {
    "binary": ["正常", "异常"],
    "multiclass": ["N 正常", "S 室上性", "V 室性", "F 融合"],
}
IMPUTATIONS = {"mean": "均值填充", "linear": "线性插值"}
SEEDS = [42, 123, 2026]
RATIOS = [0.20, 0.40, 0.60]
POSITION = "middle"


def get_conditions() -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = [
        {"name": "clean", "ratio": 0.0, "imputation": "none", "key": "clean"}
    ]
    for imputation in ("mean", "linear"):
        for ratio in RATIOS:
            conditions.append(
                {
                    "name": f"middle_{int(ratio * 100)}_{imputation}",
                    "ratio": ratio,
                    "imputation": imputation,
                    "key": f"middle_{int(ratio * 100)}_{imputation}",
                }
            )
    return conditions


def compute_auc(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[float, list[float]]:
    class_aucs: list[float] = []
    for class_index in range(probabilities.shape[1]):
        target = (y_true == class_index).astype(int)
        if target.min() == target.max():
            class_aucs.append(float("nan"))
        else:
            class_aucs.append(
                float(roc_auc_score(target, probabilities[:, class_index]))
            )
    finite = [value for value in class_aucs if np.isfinite(value)]
    macro_auc = float(np.mean(finite)) if finite else float("nan")
    return macro_auc, class_aucs


def checkpoint_path(artifacts: Path, model_name: str, task: str, seed: int) -> Path:
    return artifacts / "models" / f"{model_name}_{task}_seed{seed}.pt"


def plot_confusion_matrices(
    metrics: pd.DataFrame,
    figures_dir: Path,
    task: str,
    imputation: str,
) -> Path:
    conditions = [
        ("clean", 0),
        ("middle_20", 0.2),
        ("middle_40", 0.4),
        ("middle_60", 0.6),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for row, model in enumerate(MODELS.values()):
        for col, (condition_name, ratio) in enumerate(conditions):
            subset = metrics[
                (metrics["task"] == task)
                & (metrics["model"] == model)
                & (metrics["ratio"] == ratio)
            ]
            selected_imputation = "none" if condition_name == "clean" else imputation
            subset = subset[subset["imputation"] == selected_imputation]
            matrices = np.array(
                [np.array(json.loads(value)) for value in subset["confusion_matrix"]],
                dtype=np.float64,
            )
            matrix = matrices.sum(axis=0)
            row_sums = matrix.sum(axis=1, keepdims=True)
            normalized = np.divide(
                matrix,
                row_sums,
                out=np.zeros_like(matrix),
                where=row_sums > 0,
            )
            ax = axes[row, col]
            sns.heatmap(
                normalized,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                vmin=0,
                vmax=1,
                cbar=False,
                xticklabels=CLASS_NAMES[task],
                yticklabels=CLASS_NAMES[task],
                ax=ax,
            )
            title = "完整信号" if ratio == 0 else f"中间缺失 {int(ratio * 100)}%"
            ax.set_title(f"{model}｜{title}", fontsize=11)
            ax.set_xlabel("预测类别")
            ax.set_ylabel("真实类别")
    fig.suptitle(
        f"{'二分类' if task == 'binary' else 'AAMI 四分类'}归一化混淆矩阵（{IMPUTATIONS[imputation]}，三种子汇总）",
        fontsize=17,
    )
    fig.tight_layout()
    output = figures_dir / f"final_confusion_{task}_{imputation}.png"
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_class_recall(metrics: pd.DataFrame, figures_dir: Path, task: str) -> Path:
    n_classes = 2 if task == "binary" else 4
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    for row, model in enumerate(MODELS.values()):
        for col, imputation in enumerate(("mean", "linear")):
            ax = axes[row, col]
            subset = metrics[
                (metrics["task"] == task)
                & (metrics["model"] == model)
                & (metrics["imputation"].isin(["none", imputation]))
            ]
            for class_index in range(n_classes):
                values = []
                lower = []
                upper = []
                ratios = []
                for ratio in [0.0, *RATIOS]:
                    ratio_rows = subset[subset["ratio"] == ratio]
                    column = f"recall_{class_index}"
                    values.append(float(ratio_rows[column].mean()))
                    lower.append(float(ratio_rows[column].min()))
                    upper.append(float(ratio_rows[column].max()))
                    ratios.append(ratio * 100)
                ax.plot(
                    ratios,
                    values,
                    marker="o",
                    linewidth=2.2,
                    label=CLASS_NAMES[task][class_index],
                )
                ax.fill_between(ratios, lower, upper, alpha=0.08, linewidth=0)
            ax.set_title(f"{model}｜{IMPUTATIONS[imputation]}")
            ax.set_ylabel("分类别召回率")
            ax.set_xlabel("中间连续缺失比例（%）")
            ax.set_ylim(0, 1.02)
            ax.legend(fontsize=8)
    fig.suptitle("不同缺失比例下的分类别召回率（均值与种子范围）", fontsize=17)
    fig.tight_layout()
    output = figures_dir / f"final_class_recall_{task}.png"
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_auc_curves(metrics: pd.DataFrame, figures_dir: Path, task: str) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    for row, model in enumerate(MODELS.values()):
        for col, imputation in enumerate(("mean", "linear")):
            ax = axes[row, col]
            subset = metrics[
                (metrics["task"] == task)
                & (metrics["model"] == model)
                & (metrics["imputation"].isin(["none", imputation]))
            ]
            values = []
            lower = []
            upper = []
            ratios = []
            for ratio in [0.0, *RATIOS]:
                ratio_rows = subset[subset["ratio"] == ratio]
                values.append(float(ratio_rows["auc_macro"].mean()))
                lower.append(float(ratio_rows["auc_macro"].min()))
                upper.append(float(ratio_rows["auc_macro"].max()))
                ratios.append(ratio * 100)
            ax.plot(ratios, values, marker="o", linewidth=2.5, color="#2f6f9f")
            ax.fill_between(
                ratios, lower, upper, color="#2f6f9f", alpha=0.15, linewidth=0
            )
            ax.set_title(f"{model}｜{IMPUTATIONS[imputation]}")
            ax.set_ylabel("宏平均 AUC")
            ax.set_xlabel("中间连续缺失比例（%）")
            ax.set_ylim(0.4, 1.01)
    fig.suptitle("不同缺失比例下的 AUC（均值与种子范围）", fontsize=17)
    fig.tight_layout()
    output = figures_dir / f"final_auc_{task}.png"
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output


def choose_error_indices(
    task: str,
    y_true: np.ndarray,
    clean_pred: np.ndarray,
    missing_pred: np.ndarray,
) -> list[tuple[int, str]]:
    selected: list[tuple[int, str]] = []
    used: set[int] = set()
    if task == "binary":
        categories = [
            (
                (y_true == 1) & (clean_pred == 1) & (missing_pred == 0),
                "异常漏检：异常被预测为正常",
            ),
            (
                (y_true == 0) & (clean_pred == 0) & (missing_pred == 1),
                "正常误报：正常被预测为异常",
            ),
            ((clean_pred != y_true), "本身就是困难样本"),
        ]
    else:
        categories = [
            (
                (clean_pred == y_true) & (missing_pred == 0) & (y_true != 0),
                "异常因缺失被误判为正常",
            ),
            (
                (clean_pred == y_true)
                & (missing_pred != y_true)
                & (missing_pred != 0)
                & (y_true != 0),
                "异常类别之间混淆",
            ),
            ((clean_pred != y_true), "本身就是困难样本"),
        ]
    for mask, label in categories:
        candidates = np.flatnonzero(mask)
        candidates = [int(index) for index in candidates if int(index) not in used]
        if not candidates:
            continue
        selected.append((candidates[0], label))
        used.add(candidates[0])
        if len(selected) == 3:
            break
    return selected


def plot_error_cases(
    task: str,
    model_name: str,
    model: torch.nn.Module,
    test_signals: np.ndarray,
    y_true: np.ndarray,
    records: np.ndarray,
    figures_dir: Path,
    table_dir: Path,
    device: torch.device,
    ratio: float = 0.4,
    imputation: str = "mean",
) -> tuple[Path, Path]:
    model_label = MODELS[model_name]
    clean_normalized = normalize_signals(test_signals)
    clean_probs = predict_probability_arrays(model, clean_normalized, device)
    clean_pred = clean_probs.argmax(axis=1)

    masked, mask = inject_missing(test_signals, ratio, "middle")
    filled = impute_missing(masked, mask, imputation)
    missing_normalized = normalize_signals(filled, observed_mask=mask)
    missing_probs = predict_probability_arrays(model, missing_normalized, device)
    missing_pred = missing_probs.argmax(axis=1)

    selected = choose_error_indices(task, y_true, clean_pred, missing_pred)
    while len(selected) < 3:
        index = len(selected) * 997 % len(y_true)
        if all(existing_index != index for existing_index, _ in selected):
            selected.append((int(index), "补充示例"))
        else:
            selected.append(((int(index) + 1) % len(y_true), "补充示例"))

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    time_axis = (np.arange(test_signals.shape[1]) - test_signals.shape[1] / 2) / 360.0
    rows = []
    for ax, (index, case_name) in zip(axes, selected):
        signal = np.asarray(test_signals[index])
        imputed = impute_missing(
            inject_missing(signal, ratio, "middle")[0],
            mask,
            imputation,
        )[0]
        ax.plot(time_axis, signal, color="#9ca3af", linewidth=1.1, label="完整信号")
        ax.plot(time_axis, imputed, color="#d55e00", linewidth=1.4, label="插补后信号")
        ax.fill_between(
            time_axis,
            float(signal.min()),
            float(signal.max()),
            where=mask,
            color="#f0b27a",
            alpha=0.25,
            label="缺失区间",
        )
        true_label = CLASS_NAMES[task][int(y_true[index])]
        clean_label = CLASS_NAMES[task][int(clean_pred[index])]
        missing_label = CLASS_NAMES[task][int(missing_pred[index])]
        ax.set_title(
            f"{case_name}｜记录 {records[index]}｜真实 {true_label}｜"
            f"完整预测 {clean_label}｜40% 中间缺失预测 {missing_label}"
        )
        ax.set_ylabel("幅值")
        ax.legend(loc="upper right", fontsize=8)
        rows.append(
            {
                "task": task,
                "model": model_label,
                "seed": 42,
                "case": case_name,
                "index": index,
                "record_id": str(records[index]),
                "true_class": true_label,
                "clean_prediction": clean_label,
                "missing_prediction": missing_label,
                "clean_probability_true": float(clean_probs[index, int(y_true[index])]),
                "missing_probability_true": float(
                    missing_probs[index, int(y_true[index])]
                ),
                "missing_probability_predicted": float(
                    missing_probs[index, int(missing_pred[index])]
                ),
            }
        )
    axes[-1].set_xlabel("相对 R 峰时间（秒）")
    fig.suptitle(
        f"{model_label} 典型错误案例（40% 中间缺失，{IMPUTATIONS[imputation]}）",
        fontsize=17,
    )
    fig.tight_layout()
    figure_path = figures_dir / f"final_error_cases_{task}_{model_name}.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    table_path = table_dir / f"final_error_cases_{task}_{model_name}.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False, encoding="utf-8")
    return figure_path, table_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final confusion, recall, AUC and error-case analysis"
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed = Path(config["paths"]["processed_data"])
    artifacts = Path(config["paths"]["artifacts"])
    figures_dir = artifacts / "figures"
    table_dir = artifacts / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    test_signals, test_binary, test_multi, test_labels = load_processed_dataset(
        processed, "test"
    )
    records = test_labels["record_id"].to_numpy(dtype=str)
    conditions = get_conditions()
    metric_rows: list[dict[str, Any]] = []
    probability_cache: dict[tuple[str, str, int, str], np.ndarray] = {}

    for task in TASKS:
        y_true = test_binary if task == "binary" else test_multi
        num_classes = 2 if task == "binary" else 4
        for model_name, model_label in MODELS.items():
            for seed in args.seeds:
                path = checkpoint_path(artifacts, model_name, task, seed)
                if not path.exists():
                    print(f"Skipping missing checkpoint: {path}")
                    continue
                model, _checkpoint = load_checkpoint(path, device)
                for condition in conditions:
                    key = condition["key"]
                    if key == "clean":
                        normalized = normalize_signals(test_signals)
                        mask = np.zeros(test_signals.shape[1], dtype=bool)
                    else:
                        masked, mask = inject_missing(
                            test_signals, condition["ratio"], POSITION
                        )
                        filled = impute_missing(masked, mask, condition["imputation"])
                        normalized = normalize_signals(filled, observed_mask=mask)
                    probabilities = predict_probability_arrays(
                        model, normalized, device
                    )
                    predictions = probabilities.argmax(axis=1)
                    metrics = classification_metrics(
                        y_true, predictions, num_classes=num_classes
                    )
                    auc_macro, class_aucs = compute_auc(y_true, probabilities)
                    recalls = metrics["class_recall"]
                    row: dict[str, Any] = {
                        "task": task,
                        "model": model_label,
                        "seed": seed,
                        "condition": condition["name"],
                        "ratio": condition["ratio"],
                        "imputation": condition["imputation"],
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "weighted_f1": metrics["weighted_f1"],
                        "auc_macro": auc_macro,
                        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                        "missing_samples": int(mask.sum()),
                    }
                    for class_index in range(num_classes):
                        row[f"recall_{class_index}"] = float(recalls[class_index])
                        row[f"auc_class_{class_index}"] = class_aucs[class_index]
                    metric_rows.append(row)
                    probability_cache[(task, model_name, seed, key)] = probabilities
                    print(
                        f"{task:10s} {model_label:7s} seed={seed} {condition['name']:18s} "
                        f"acc={metrics['accuracy']:.4f} f1={metrics['macro_f1']:.4f} auc={auc_macro:.4f}"
                    )

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_path = table_dir / "final_analysis_metrics.csv"
    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8")

    for task in TASKS:
        for imputation in ("mean", "linear"):
            path = plot_confusion_matrices(metrics_frame, figures_dir, task, imputation)
            print(f"Saved confusion matrix: {path}")
        path = plot_class_recall(metrics_frame, figures_dir, task)
        print(f"Saved recall figure: {path}")
        path = plot_auc_curves(metrics_frame, figures_dir, task)
        print(f"Saved AUC figure: {path}")

    # Save per-run probabilities for reproducibility of AUC and error analysis.
    for (task, model_name, seed, condition), probabilities in probability_cache.items():
        path = (
            table_dir
            / f"final_analysis_probs_{task}_{model_name}_seed{seed}_{condition}.npz"
        )
        np.savez_compressed(path, probabilities=probabilities)

    for task in TASKS:
        model_name = "cnn1d"
        path = checkpoint_path(artifacts, model_name, task, 42)
        if not path.exists():
            continue
        model, _ = load_checkpoint(path, device)
        y_true = test_binary if task == "binary" else test_multi
        figure_path, table_path = plot_error_cases(
            task=task,
            model_name=model_name,
            model=model,
            test_signals=test_signals,
            y_true=y_true,
            records=records,
            figures_dir=figures_dir,
            table_dir=table_dir,
            device=device,
        )
        print(f"Saved error cases: {figure_path}")
        print(f"Saved error case table: {table_path}")

    print(f"Saved final metrics: {metrics_path}")


if __name__ == "__main__":
    main()
