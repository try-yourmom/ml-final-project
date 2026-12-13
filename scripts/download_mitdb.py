from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import wfdb

from ecg_missing.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the MIT-BIH Arrhythmia Database"
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    destination = Path(config["paths"]["raw_data"])
    if not destination.is_absolute():
        destination = ROOT / destination
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MIT-BIH to: {destination}")
    wfdb.dl_database(
        "mitdb",
        dl_dir=str(destination),
        annotators=["atr"],
        overwrite=False,
        verbose=True,
    )
    print("Download complete.")


if __name__ == "__main__":
    main()
