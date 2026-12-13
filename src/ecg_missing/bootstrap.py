from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def metrics_from_confusion(matrix: np.ndarray) -> tuple[float, float]:
    """Return accuracy and macro-F1 from one confusion matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    total = matrix.sum()
    accuracy = float(np.trace(matrix) / total) if total > 0 else 0.0
    true_positive = np.diag(matrix)
    predicted = matrix.sum(axis=0)
    support = matrix.sum(axis=1)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=support > 0,
    )
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator > 0,
    )
    macro_f1 = float(f1.mean())
    return accuracy, macro_f1


def per_record_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    record_ids: np.ndarray,
    num_classes: int,
) -> tuple[list[str], np.ndarray]:
    records = sorted(np.unique(record_ids).tolist())
    matrices = np.zeros((len(records), num_classes, num_classes), dtype=np.int64)
    for index, record in enumerate(records):
        mask = record_ids == record
        matrices[index] = confusion_matrix(
            y_true[mask],
            y_pred[mask],
            labels=list(range(num_classes)),
        )
    return records, matrices


def bootstrap_condition(
    matrices: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    accuracy = np.empty(len(bootstrap_indices), dtype=np.float64)
    macro_f1 = np.empty(len(bootstrap_indices), dtype=np.float64)
    for index, sampled_records in enumerate(bootstrap_indices):
        matrix = matrices[sampled_records].sum(axis=0)
        accuracy[index], macro_f1[index] = metrics_from_confusion(matrix)
    return accuracy, macro_f1


def bootstrap_predictions(
    predictions_path: str | Path,
    metrics_path: str | Path,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    predictions = np.load(predictions_path, allow_pickle=False)
    y_true = predictions["y_true"]
    record_ids = predictions["record_ids"]
    num_classes = int(max(y_true.max(), predictions["clean"].max())) + 1
    records, clean_matrices = per_record_confusions(
        y_true,
        predictions["clean"],
        record_ids,
        num_classes,
    )
    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(0, len(records), size=(n_bootstrap, len(records)))
    clean_accuracy, clean_f1 = bootstrap_condition(clean_matrices, bootstrap_indices)
    actual_clean_accuracy, actual_clean_f1 = metrics_from_confusion(
        clean_matrices.sum(axis=0)
    )

    metrics = pd.read_csv(metrics_path)
    groups = (
        metrics[["imputation", "position"]]
        .drop_duplicates()
        .sort_values(["imputation", "position"])
    )
    rows: list[dict[str, Any]] = []
    for _, group in groups.iterrows():
        imputation = str(group["imputation"])
        position = str(group["position"])
        rows.append(
            {
                "ratio": 0.0,
                "position": position,
                "imputation": imputation,
                "actual_accuracy": actual_clean_accuracy,
                "actual_macro_f1": actual_clean_f1,
                "accuracy_mean": float(clean_accuracy.mean()),
                "accuracy_ci_low": float(np.percentile(clean_accuracy, 2.5)),
                "accuracy_ci_high": float(np.percentile(clean_accuracy, 97.5)),
                "macro_f1_mean": float(clean_f1.mean()),
                "macro_f1_ci_low": float(np.percentile(clean_f1, 2.5)),
                "macro_f1_ci_high": float(np.percentile(clean_f1, 97.5)),
                "n_bootstrap": n_bootstrap,
            }
        )
        condition_rows = metrics[
            (metrics["imputation"] == imputation) & (metrics["position"] == position)
        ].sort_values("ratio")
        for _, row in condition_rows.iterrows():
            ratio = float(row["ratio"])
            if ratio == 0.0:
                continue
            key = f"{imputation}_{position}_{ratio:.2f}"
            condition_predictions = predictions[key]
            _, matrices = per_record_confusions(
                y_true,
                condition_predictions,
                record_ids,
                num_classes,
            )
            accuracy_samples, f1_samples = bootstrap_condition(
                matrices, bootstrap_indices
            )
            actual_matrix = matrices.sum(axis=0)
            actual_accuracy, actual_f1 = metrics_from_confusion(actual_matrix)
            rows.append(
                {
                    "ratio": ratio,
                    "position": position,
                    "imputation": imputation,
                    "actual_accuracy": actual_accuracy,
                    "actual_macro_f1": actual_f1,
                    "accuracy_mean": float(accuracy_samples.mean()),
                    "accuracy_ci_low": float(np.percentile(accuracy_samples, 2.5)),
                    "accuracy_ci_high": float(np.percentile(accuracy_samples, 97.5)),
                    "macro_f1_mean": float(f1_samples.mean()),
                    "macro_f1_ci_low": float(np.percentile(f1_samples, 2.5)),
                    "macro_f1_ci_high": float(np.percentile(f1_samples, 97.5)),
                    "n_bootstrap": n_bootstrap,
                }
            )
    return pd.DataFrame(rows)
