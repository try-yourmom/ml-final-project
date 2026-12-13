from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_missing.config import ensure_output_dirs, load_config
from ecg_missing.evaluation import evaluate_missing_conditions
from ecg_missing.plotting import plot_metric_curves


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate continuous missing robustness"
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    results, failures, metadata = evaluate_missing_conditions(
        config,
        checkpoint_path=args.checkpoint,
        output_name=args.name,
    )
    output_name = args.name or Path(args.checkpoint).stem
    figure_dir = Path(config["paths"]["artifacts"]) / "figures"
    for metric in ("accuracy", "macro_f1"):
        for path in plot_metric_curves(results, figure_dir, output_name, metric=metric):
            print(f"Saved figure: {path}")
    print(f"Metrics: {metadata['metrics_csv']}")
    print(f"Failure thresholds: {metadata['failure_thresholds_csv']}")
    print(failures.to_string(index=False))


if __name__ == "__main__":
    main()
