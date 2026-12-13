from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

AAMI_MAP: dict[str, str] = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "a": "S",
    "J": "S",
    "A": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
}
AAMI_TO_ID = {"N": 0, "S": 1, "V": 2, "F": 3}
AAMI_TO_BINARY = {"N": 0, "S": 1, "V": 1, "F": 1}

DS1_RECORDS = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]


def _find_lead_index(record: wfdb.Record, lead: str) -> int:
    names = [name.upper() for name in record.sig_name]
    try:
        return names.index(lead.upper())
    except ValueError as exc:
        raise ValueError(
            f"Record {record.record_name} does not contain lead {lead}: {record.sig_name}"
        ) from exc


def extract_record(
    raw_dir: str | Path,
    record_name: str,
    lead: str,
    sampling_rate: int,
    window_seconds: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Extract fixed windows centred on annotated beats from one record."""
    raw_dir = Path(raw_dir)
    base = raw_dir / record_name
    header = wfdb.rdheader(str(base))
    lead_index = _find_lead_index(header, lead)
    record = wfdb.rdrecord(str(base), channels=[lead_index])
    annotations = wfdb.rdann(str(base), "atr")

    signal = np.asarray(record.p_signal[:, 0], dtype=np.float32)
    half_window = round(window_seconds * sampling_rate / 2)
    length = round(window_seconds * sampling_rate)
    windows: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []

    for sample, symbol in zip(annotations.sample, annotations.symbol):
        aami = AAMI_MAP.get(symbol)
        if aami is None:
            continue
        start = int(sample) - half_window
        stop = start + length
        if start < 0 or stop > len(signal):
            continue
        window = signal[start:stop]
        if not np.isfinite(window).all():
            continue
        windows.append(window)
        rows.append(
            {
                "record_id": record_name,
                "sample": int(sample),
                "annotation": symbol,
                "aami": aami,
                "y_binary": AAMI_TO_BINARY[aami],
                "y_multiclass": AAMI_TO_ID[aami],
            }
        )

    if not windows:
        raise RuntimeError(
            f"No valid AAMI beat windows extracted from record {record_name}"
        )
    return np.stack(windows).astype(np.float32), pd.DataFrame(rows)


def make_splits(
    record_ids: list[str],
    test_records: list[str],
    val_records: list[str],
) -> dict[str, list[str]]:
    """Create a patient-independent DS1/DS2 split."""
    available = set(record_ids)
    test = [record for record in test_records if record in available]
    validation = [record for record in val_records if record in available]
    ds1 = [record for record in DS1_RECORDS if record in available]
    train = [record for record in ds1 if record not in set(validation)]
    if not train or not validation or not test:
        raise ValueError("Train, validation and test splits must all be non-empty")
    return {
        "train": sorted(train),
        "validation": sorted(validation),
        "test": sorted(test),
    }


def prepare_dataset(config: dict[str, Any]) -> Path:
    """Read MIT-BIH, extract beat windows and persist a reusable dataset."""
    raw_dir = Path(config["paths"]["raw_data"])
    processed_dir = Path(config["paths"]["processed_data"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = config["dataset"]
    exclude = set(dataset_cfg.get("exclude_records", []))
    record_names = sorted(
        path.stem for path in raw_dir.glob("*.hea") if path.stem not in exclude
    )
    if not record_names:
        raise FileNotFoundError(f"No WFDB headers found under {raw_dir}")

    all_signals: list[np.ndarray] = []
    all_frames: list[pd.DataFrame] = []
    per_record: dict[str, dict[str, Any]] = {}

    for record_name in tqdm(record_names, desc="Extracting MIT-BIH records"):
        signals, labels = extract_record(
            raw_dir=raw_dir,
            record_name=record_name,
            lead=dataset_cfg["lead"],
            sampling_rate=int(dataset_cfg["sampling_rate"]),
            window_seconds=float(dataset_cfg["window_seconds"]),
        )
        all_signals.append(signals)
        all_frames.append(labels)
        per_record[record_name] = {
            "beats": len(labels),
            "binary": {
                str(k): int(v) for k, v in labels["y_binary"].value_counts().items()
            },
            "aami": {str(k): int(v) for k, v in labels["aami"].value_counts().items()},
        }

    signals = np.concatenate(all_signals, axis=0).astype(np.float32)
    labels = pd.concat(all_frames, ignore_index=True)
    if len(signals) != len(labels):
        raise RuntimeError("Signal/label length mismatch after concatenation")

    np.save(processed_dir / "signals.npy", signals)
    labels.to_csv(processed_dir / "labels.csv", index=False, encoding="utf-8")

    splits = make_splits(
        record_ids=record_names,
        test_records=dataset_cfg["test_records"],
        val_records=dataset_cfg["val_records"],
    )
    split_payload = {
        "protocol": "MIT-BIH DS1/DS2 patient-independent split",
        "lead": dataset_cfg["lead"],
        "window_seconds": dataset_cfg["window_seconds"],
        "sampling_rate": dataset_cfg["sampling_rate"],
        "splits": splits,
    }
    with (processed_dir / "split.json").open("w", encoding="utf-8") as handle:
        json.dump(split_payload, handle, ensure_ascii=False, indent=2)

    assigned_records = set().union(*(set(records) for records in splits.values()))
    unassigned_records = set(record_names) - assigned_records
    if unassigned_records:
        raise ValueError(
            "Every processed record must belong to a split. "
            f"Unassigned records: {sorted(unassigned_records)}"
        )
    if sum(len(set(records)) for records in splits.values()) != len(assigned_records):
        raise ValueError("A record appears in more than one split")
    stats: dict[str, Any] = {
        "records": len(record_names),
        "beats": len(labels),
        "window_samples": int(signals.shape[1]),
        "binary_counts": {
            str(k): int(v) for k, v in labels["y_binary"].value_counts().items()
        },
        "aami_counts": {
            str(k): int(v) for k, v in labels["aami"].value_counts().items()
        },
        "splits": {
            name: {
                "records": records,
                "beats": int(labels["record_id"].isin(records).sum()),
                "binary_counts": {
                    str(k): int(v)
                    for k, v in labels.loc[
                        labels["record_id"].isin(records), "y_binary"
                    ]
                    .value_counts()
                    .items()
                },
                "aami_counts": {
                    str(k): int(v)
                    for k, v in labels.loc[labels["record_id"].isin(records), "aami"]
                    .value_counts()
                    .items()
                },
            }
            for name, records in splits.items()
        },
        "per_record": per_record,
    }
    with (processed_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print(f"Saved {len(signals):,} beats to {processed_dir}")
    print(
        f"Train records: {len(splits['train'])}, validation: {len(splits['validation'])}, test: {len(splits['test'])}"
    )
    print(f"Binary counts: {stats['binary_counts']}")
    print(f"AAMI counts: {stats['aami_counts']}")
    return processed_dir


def load_processed_dataset(
    processed_dir: str | Path,
    split: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load one split from disk."""
    processed_dir = Path(processed_dir)
    signals = np.load(processed_dir / "signals.npy", mmap_mode="r")
    labels = pd.read_csv(processed_dir / "labels.csv", dtype={"record_id": str})
    with (processed_dir / "split.json").open("r", encoding="utf-8") as handle:
        splits = json.load(handle)["splits"]
    if split not in splits:
        raise KeyError(f"Unknown split: {split}")
    mask = labels["record_id"].isin(splits[split]).to_numpy()
    indices = np.flatnonzero(mask)
    subset = labels.iloc[indices].reset_index(drop=True)
    return (
        signals[indices],
        subset["y_binary"].to_numpy(np.int64),
        subset["y_multiclass"].to_numpy(np.int64),
        subset,
    )
