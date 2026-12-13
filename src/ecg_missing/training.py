from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from .augmentation import augment_batch, normalize_batch
from .data import load_processed_dataset
from .metrics import classification_metrics
from .missing import impute_missing, inject_missing, normalize_signals
from .models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()


class ECGDataset(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray) -> None:
        self.signals = np.asarray(signals, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.signals[index]), torch.tensor(self.labels[index])


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    macro_f1: float


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> EpochResult:
    model.eval()
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for signals, labels in loader:
        signals = (
            torch.from_numpy(normalize_batch(signals.numpy()))
            .unsqueeze(1)
            .to(device, non_blocking=True)
        )
        labels = labels.to(device, non_blocking=True)
        logits = model(signals)
        loss = criterion(logits, labels)
        losses.append(float(loss.item()) * len(labels))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.cpu().numpy())
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    metrics = classification_metrics(y_true, y_pred, num_classes=num_classes)
    return EpochResult(
        loss=float(np.sum(losses) / len(y_true)),
        accuracy=float(metrics["accuracy"]),
        macro_f1=float(metrics["macro_f1"]),
    )


@torch.no_grad()
def evaluate_robust_validation(
    model: nn.Module,
    signals: np.ndarray,
    labels: np.ndarray,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    augmentation_cfg: dict[str, Any],
    batch_size: int = 1024,
) -> EpochResult:
    """Average validation performance across clean and missing conditions."""
    model.eval()
    signals = np.asarray(signals, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)

    def infer(normalized: np.ndarray) -> tuple[float, float, float]:
        logits_batches: list[torch.Tensor] = []
        for start in range(0, len(normalized), batch_size):
            batch = (
                torch.from_numpy(normalized[start : start + batch_size])
                .unsqueeze(1)
                .to(device)
            )
            logits_batches.append(model(batch))
        logits = torch.cat(logits_batches, dim=0)
        targets = torch.from_numpy(labels).to(device)
        loss = float(criterion(logits, targets).item())
        predictions = logits.argmax(dim=1).cpu().numpy()
        metrics = classification_metrics(labels, predictions, num_classes=num_classes)
        return loss, float(metrics["accuracy"]), float(metrics["macro_f1"])

    losses: list[float] = []
    accuracies: list[float] = []
    f1_scores: list[float] = []
    clean_loss, clean_accuracy, clean_f1 = infer(normalize_batch(signals))
    losses.append(clean_loss)
    accuracies.append(clean_accuracy)
    f1_scores.append(clean_f1)

    ratios = [
        float(value)
        for value in augmentation_cfg.get("validation_ratios", [0.2, 0.4, 0.6])
    ]
    positions = list(augmentation_cfg.get("positions", ["start", "middle", "end"]))
    imputations = list(augmentation_cfg.get("imputations", ["mean", "linear"]))
    for ratio in ratios:
        for position in positions:
            for imputation in imputations:
                masked, mask = inject_missing(signals, ratio, position)
                filled = impute_missing(masked, mask, imputation)
                normalized = normalize_signals(filled, observed_mask=mask)
                loss, accuracy, macro_f1 = infer(normalized)
                losses.append(loss)
                accuracies.append(accuracy)
                f1_scores.append(macro_f1)
    return EpochResult(
        loss=float(np.mean(losses)),
        accuracy=float(np.mean(accuracies)),
        macro_f1=float(np.mean(f1_scores)),
    )


def train_model(
    config: dict[str, Any],
    task: str | None = None,
    model_name: str | None = None,
    run_name: str | None = None,
) -> Path:
    training_cfg = config["training"]
    task = task or training_cfg.get("task", "binary")
    model_name = model_name or training_cfg.get("model", "cnn1d")
    if task not in {"binary", "multiclass"}:
        raise ValueError(f"Unsupported task: {task}")
    num_classes = 2 if task == "binary" else 4
    seed = int(config["project"]["seed"])
    seed_everything(seed)

    processed = Path(config["paths"]["processed_data"])
    train_signals, train_binary, train_multi, _ = load_processed_dataset(
        processed, "train"
    )
    val_signals, val_binary, val_multi, _ = load_processed_dataset(
        processed, "validation"
    )
    train_labels = train_binary if task == "binary" else train_multi
    val_labels = val_binary if task == "binary" else val_multi

    train_dataset = ECGDataset(train_signals, train_labels)
    val_dataset = ECGDataset(val_signals, val_labels)

    batch_size = int(training_cfg["batch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(training_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=int(training_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    augmentation_cfg = config.get("augmentation", {"enabled": False})
    augmentation_rng = np.random.default_rng(seed + 1701)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=num_classes).to(device)
    class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    class_weights = class_counts.sum() / (num_classes * np.maximum(class_counts, 1.0))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(training_cfg["scheduler_factor"]),
        patience=int(training_cfg["scheduler_patience"]),
    )

    artifacts = Path(config["paths"]["artifacts"])
    run_name = run_name or f"{model_name}_{task}_seed{seed}"
    checkpoint_path = artifacts / "models" / f"{run_name}.pt"
    log_path = Path(config["paths"]["logs"]) / f"{run_name}.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    max_epochs = int(training_cfg["epochs"])
    patience = int(training_cfg["patience"])

    print(f"Device: {device}")
    print(
        f"Task: {task}; model: {model_name}; train={len(train_dataset):,}; val={len(val_dataset):,}"
    )
    print(f"Missing augmentation: {bool(augmentation_cfg.get('enabled', False))}")
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for signals, labels in train_loader:
            input_array = augment_batch(
                signals.numpy(), augmentation_rng, augmentation_cfg
            )
            signals = (
                torch.from_numpy(input_array).unsqueeze(1).to(device, non_blocking=True)
            )
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)

        train_loss = running_loss / max(seen, 1)
        validation_mode = "clean"
        if augmentation_cfg.get("enabled", False) and augmentation_cfg.get(
            "validation_on_missing", False
        ):
            validation_mode = "clean+missing"
            val_result = evaluate_robust_validation(
                model,
                val_signals,
                val_labels,
                criterion,
                device,
                num_classes,
                augmentation_cfg,
            )
        else:
            val_result = evaluate_model(
                model, val_loader, criterion, device, num_classes
            )
        scheduler.step(val_result.macro_f1)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_result.loss,
            "val_accuracy": val_result.accuracy,
            "val_macro_f1": val_result.macro_f1,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "validation_mode": validation_mode,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{max_epochs} "
            f"train_loss={train_loss:.4f} val_acc={val_result.accuracy:.4f} "
            f"val_macro_f1={val_result.macro_f1:.4f}"
        )

        if val_result.macro_f1 > best_f1 + 1e-6:
            best_f1 = val_result.macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "task": task,
                    "num_classes": num_classes,
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_f1,
                    "config": config,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after epoch {epoch}")
                break

    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_name": run_name,
                "model": model_name,
                "task": task,
                "seed": seed,
                "device": str(device),
                "missing_augmentation": bool(augmentation_cfg.get("enabled", False)),
                "validation_mode": validation_mode,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "checkpoint": str(checkpoint_path),
                "history": history,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Best validation macro-F1: {best_f1:.4f} at epoch {best_epoch}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Log: {log_path}")
    return checkpoint_path


def load_checkpoint(path: str | Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(
        checkpoint["model_name"], num_classes=int(checkpoint["num_classes"])
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
