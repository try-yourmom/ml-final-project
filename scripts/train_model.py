from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_missing.config import ensure_output_dirs, load_config
from ecg_missing.training import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an ECG classifier")
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--task", choices=["binary", "multiclass"], default=None)
    parser.add_argument("--model", choices=["cnn1d", "bilstm"], default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["project"]["seed"] = args.seed
    if args.augment is not None:
        config.setdefault("augmentation", {})["enabled"] = args.augment
    ensure_output_dirs(config)
    train_model(config, task=args.task, model_name=args.model, run_name=args.run_name)


if __name__ == "__main__":
    main()
