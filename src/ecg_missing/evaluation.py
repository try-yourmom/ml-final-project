from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .data import load_processed_dataset
from .metrics import classification_metrics
from .missing import impute_missing, inject_missing, normalize_signals
from .training import load_checkpoint


class ArrayDataset(Dataset):
    def __init__(self, signals: np.ndarray) -> None:
        self.signals = np.asarray(signals, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.signals[index]).unsqueeze(0)


@torch.no_grad()
def predict_probability_arrays(
    model: torch.nn.Module,
    signals: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Return class probabilities for an array of normalized signals."""
    loader = DataLoader(
        ArrayDataset(signals), batch_size=batch_size, shuffle=False, num_workers=0
    )
    outputs: list[np.ndarray] = []
    model.eval()
    for batch in loader:
        logits = model(batch.to(device, non_blocking=True))
        outputs.append(torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def predict_arrays(
    model: torch.nn.Module,
    signals: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    loader = DataLoader(
        ArrayDataset(signals), batch_size=batch_size, shuffle=False, num_workers=0
    )
    outputs: list[np.ndarray] = []
    model.eval()
    for batch in loader:
        logits = model(batch.to(device, non_blocking=True))
        outputs.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(outputs)


def first_failure_ratio(
    frame: pd.DataFrame,
    baseline_accuracy: float,
    threshold_pp: float,
) -> float | None:
    """First measured ratio whose absolute accuracy drop persists at longer ratios."""
    ordered = frame.sort_values("ratio")
    drops = (baseline_accuracy - ordered["accuracy"]) * 100.0
    persistent = []
    remains_failed = True
    for drop in drops.iloc[::-1]:
        remains_failed = remains_failed and bool(drop >= threshold_pp)
        persistent.append(remains_failed)
    persistent = list(reversed(persistent))
    for ratio, failed in zip(ordered["ratio"], persistent):
        if ratio > 0 and failed:
            return float(ratio)
    return None


def evaluate_missing_conditions(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    output_name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    task = checkpoint["task"]
    num_classes = int(checkpoint["num_classes"])

    processed = Path(config["paths"]["processed_data"])
    test_signals, test_binary, test_multi, test_labels = load_processed_dataset(
        processed, "test"
    )
    y_true = test_binary if task == "binary" else test_multi
    missing_cfg = config["missing"]
    ratios = [float(value) for value in missing_cfg["ratios"]]
    positions = list(missing_cfg["positions"])
    imputations = list(missing_cfg["imputations"])
    threshold_pp = float(missing_cfg["failure_drop_pp"])

    clean_normalized = normalize_signals(np.asarray(test_signals))
    clean_predictions = predict_arrays(model, clean_normalized, device)
    clean_metrics = classification_metrics(
        y_true, clean_predictions, num_classes=num_classes
    )
    print(
        f"Clean test: accuracy={clean_metrics['accuracy']:.4f}, "
        f"macro_f1={clean_metrics['macro_f1']:.4f}, n={clean_metrics['n_samples']:,}"
    )

    rows: list[dict[str, Any]] = []
    predictions_store: dict[str, np.ndarray] = {
        "clean": clean_predictions.astype(np.int8),
    }
    start_time = time.time()
    for imputation in imputations:
        for position in positions:
            baseline_row = {
                "ratio": 0.0,
                "position": position,
                "imputation": imputation,
                "missing_samples": 0,
                **{
                    key: value
                    for key, value in clean_metrics.items()
                    if key != "confusion_matrix"
                },
                "confusion_matrix": json.dumps(clean_metrics["confusion_matrix"]),
            }
            rows.append(baseline_row)
            for ratio in ratios:
                if ratio == 0.0:
                    continue
                masked, mask = inject_missing(test_signals, ratio, position)
                filled = impute_missing(masked, mask, imputation)
                normalized = normalize_signals(filled, observed_mask=mask)
                predictions = predict_arrays(model, normalized, device)
                metrics = classification_metrics(
                    y_true, predictions, num_classes=num_classes
                )
                rows.append(
                    {
                        "ratio": ratio,
                        "position": position,
                        "imputation": imputation,
                        "missing_samples": int(mask.sum()),
                        **{
                            key: value
                            for key, value in metrics.items()
                            if key != "confusion_matrix"
                        },
                        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                    }
                )
                predictions_store[f"{imputation}_{position}_{ratio:.2f}"] = (
                    predictions.astype(np.int8)
                )
                print(
                    f"{imputation:6s} {position:6s} ratio={ratio:.2f} "
                    f"acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}"
                )

    results = pd.DataFrame(rows)
    failure_rows: list[dict[str, Any]] = []
    for (imputation, position), group in results.groupby(["imputation", "position"]):
        threshold = first_failure_ratio(
            group, float(clean_metrics["accuracy"]), threshold_pp
        )
        failure_rows.append(
            {
                "imputation": imputation,
                "position": position,
                "baseline_accuracy": float(clean_metrics["accuracy"]),
                "failure_drop_pp": threshold_pp,
                "first_failure_ratio": threshold,
            }
        )
    failures = pd.DataFrame(failure_rows)

    artifacts = Path(config["paths"]["artifacts"])
    output_name = output_name or Path(checkpoint_path).stem
    table_dir = artifacts / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / f"{output_name}_missing_metrics.csv"
    failure_path = table_dir / f"{output_name}_failure_thresholds.csv"
    results.to_csv(csv_path, index=False, encoding="utf-8")
    failures.to_csv(failure_path, index=False, encoding="utf-8")

    predictions_path = table_dir / f"{output_name}_predictions.npz"
    np.savez_compressed(
        predictions_path,
        y_true=y_true,
        record_ids=test_labels["record_id"].to_numpy(dtype=str),
        **predictions_store,
    )

    metadata = {
        "checkpoint": str(checkpoint_path),
        "model": checkpoint["model_name"],
        "task": task,
        "device": str(device),
        "test_records": sorted(test_labels["record_id"].unique().tolist()),
        "clean_metrics": clean_metrics,
        "runtime_seconds": time.time() - start_time,
        "metrics_csv": str(csv_path),
        "failure_thresholds_csv": str(failure_path),
        "predictions_npz": str(predictions_path),
    }
    with (table_dir / f"{output_name}_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return results, failures, metadata
