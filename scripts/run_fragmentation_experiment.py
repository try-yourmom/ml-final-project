from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_missing.config import ensure_output_dirs, load_config
from ecg_missing.data import load_processed_dataset
from ecg_missing.evaluation import predict_arrays
from ecg_missing.metrics import classification_metrics
from ecg_missing.missing import impute_missing, inject_multi_missing, normalize_signals
from ecg_missing.training import load_checkpoint


def evaluate_fragmentation(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    output_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    task = checkpoint["task"]
    num_classes = int(checkpoint["num_classes"])

    processed = Path(config["paths"]["processed_data"])
    test_signals, test_binary, test_multi, test_labels = load_processed_dataset(
        processed, "test"
    )
    y_true = test_binary if task == "binary" else test_multi
    frag_cfg = config["fragmentation"]
    ratios = [float(value) for value in frag_cfg["ratios"]]
    segment_counts = [int(value) for value in frag_cfg["segment_counts"]]
    imputations = list(frag_cfg["imputations"])

    clean_predictions = predict_arrays(model, normalize_signals(test_signals), device)
    clean_metrics = classification_metrics(
        y_true, clean_predictions, num_classes=num_classes
    )
    print(
        f"Clean test: accuracy={clean_metrics['accuracy']:.4f}, "
        f"macro_f1={clean_metrics['macro_f1']:.4f}, n={clean_metrics['n_samples']:,}"
    )

    rows: list[dict[str, Any]] = []
    predictions_store: dict[str, np.ndarray] = {
        "clean": clean_predictions.astype(np.int8)
    }
    start_time = time.time()
    for imputation in imputations:
        for ratio in ratios:
            for num_segments in segment_counts:
                masked, mask = inject_multi_missing(test_signals, ratio, num_segments)
                filled = impute_missing(masked, mask, imputation)
                normalized = normalize_signals(filled, observed_mask=mask)
                predictions = predict_arrays(model, normalized, device)
                metrics = classification_metrics(
                    y_true, predictions, num_classes=num_classes
                )
                rows.append(
                    {
                        "ratio": ratio,
                        "num_segments": num_segments,
                        "imputation": imputation,
                        "missing_samples": int(mask.sum()),
                        "mask_fraction": float(mask.mean()),
                        **{
                            key: value
                            for key, value in metrics.items()
                            if key != "confusion_matrix"
                        },
                        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
                    }
                )
                key = f"{imputation}_k{num_segments}_{ratio:.2f}"
                predictions_store[key] = predictions.astype(np.int8)
                print(
                    f"{imputation:6s} segments={num_segments} ratio={ratio:.2f} "
                    f"acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}"
                )

    results = pd.DataFrame(rows)
    artifacts = Path(config["paths"]["artifacts"])
    output_name = output_name or Path(checkpoint_path).stem
    table_dir = artifacts / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = table_dir / f"{output_name}_fragmentation_metrics.csv"
    predictions_path = table_dir / f"{output_name}_fragmentation_predictions.npz"
    results.to_csv(metrics_path, index=False, encoding="utf-8")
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
        "metrics_csv": str(metrics_path),
        "predictions_npz": str(predictions_path),
    }
    with (table_dir / f"{output_name}_fragmentation_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return results, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate single vs fragmented missing segments"
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    results, metadata = evaluate_fragmentation(config, args.checkpoint, args.name)
    print(f"Metrics: {metadata['metrics_csv']}")
    print(f"Predictions: {metadata['predictions_npz']}")
    print(
        results[
            ["imputation", "ratio", "num_segments", "accuracy", "macro_f1"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
