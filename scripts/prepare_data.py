from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_missing.config import ensure_output_dirs, load_config
from ecg_missing.data import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MIT-BIH beat windows")
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    prepare_dataset(config)


if __name__ == "__main__":
    main()
