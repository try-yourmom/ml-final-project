from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ecg_missing.bootstrap import (
    bootstrap_condition,
    metrics_from_confusion,
    per_record_confusions,
)


def bootstrap_fragmentation(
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
    rows: list[dict[str, Any]] = []
    groups = (
        metrics[["imputation", "ratio", "num_segments"]]
        .drop_duplicates()
        .sort_values(["imputation", "ratio", "num_segments"])
    )
    for _, group in groups.iterrows():
        imputation = str(group["imputation"])
        ratio = float(group["ratio"])
        num_segments = int(group["num_segments"])
        key = f"{imputation}_k{num_segments}_{ratio:.2f}"
        _, matrices = per_record_confusions(
            y_true,
            predictions[key],
            record_ids,
            num_classes,
        )
        accuracy_samples, f1_samples = bootstrap_condition(matrices, bootstrap_indices)
        actual_accuracy, actual_f1 = metrics_from_confusion(matrices.sum(axis=0))
        rows.append(
            {
                "ratio": ratio,
                "num_segments": num_segments,
                "imputation": imputation,
                "actual_accuracy": actual_accuracy,
                "actual_macro_f1": actual_f1,
                "accuracy_mean": float(accuracy_samples.mean()),
                "accuracy_ci_low": float(np.percentile(accuracy_samples, 2.5)),
                "accuracy_ci_high": float(np.percentile(accuracy_samples, 97.5)),
                "macro_f1_mean": float(f1_samples.mean()),
                "macro_f1_ci_low": float(np.percentile(f1_samples, 2.5)),
                "macro_f1_ci_high": float(np.percentile(f1_samples, 97.5)),
                "clean_accuracy": actual_clean_accuracy,
                "clean_macro_f1": actual_clean_f1,
                "clean_accuracy_ci_low": float(np.percentile(clean_accuracy, 2.5)),
                "clean_accuracy_ci_high": float(np.percentile(clean_accuracy, 97.5)),
                "clean_macro_f1_ci_low": float(np.percentile(clean_f1, 2.5)),
                "clean_macro_f1_ci_high": float(np.percentile(clean_f1, 97.5)),
                "n_bootstrap": n_bootstrap,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap fragmented-missing metrics")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = bootstrap_fragmentation(
        args.predictions,
        args.metrics,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")
    print(f"Saved bootstrap results: {output}")


if __name__ == "__main__":
    main()
