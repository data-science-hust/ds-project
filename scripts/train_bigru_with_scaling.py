from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.correction.loader import load_dev, load_subset, load_test, load_train_set
from ds_project.modeling.bigru import BiGRUClassifier, BiGRUConfig
from ds_project.modeling.sequence import SequenceDataset, load_sequence_split


class TorchSequenceDataset(Dataset):
    def __init__(self, dataset: SequenceDataset) -> None:
        self.token_ids = torch.as_tensor(dataset.token_ids, dtype=torch.long)
        self.lengths = torch.as_tensor(dataset.lengths, dtype=torch.long)
        self.labels = None
        if dataset.labels is not None:
            self.labels = torch.as_tensor(dataset.labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "token_ids": self.token_ids[index],
            "length": self.lengths[index],
        }
        if self.labels is not None:
            item["label"] = self.labels[index]
        return item


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    class_precision = precision_score(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    class_recall = recall_score(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    class_f1 = f1_score(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )

    result: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "non_clickbait_precision": float(class_precision[0]),
        "non_clickbait_recall": float(class_recall[0]),
        "non_clickbait_f1": float(class_f1[0]),
        "clickbait_precision": float(class_precision[1]),
        "clickbait_recall": float(class_recall[1]),
        "clickbait_f1": float(class_f1[1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "support_non_clickbait": int((y_true == 0).sum()),
        "support_clickbait": int((y_true == 1).sum()),
    }

    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        result["pr_auc"] = float(average_precision_score(y_true, probabilities))
    return result


@torch.no_grad()
def predict_probabilities(
    model: BiGRUClassifier,
    dataset: SequenceDataset,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(TorchSequenceDataset(dataset), batch_size=batch_size, shuffle=False)
    result = []
    for batch in loader:
        token_ids = batch["token_ids"].to(device)
        lengths = batch["length"].to(device)
        probabilities = torch.sigmoid(model(token_ids, lengths))
        result.append(probabilities.cpu().numpy())
    if not result:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(result).astype(np.float32)


def evaluate(
    model: BiGRUClassifier,
    dataset: SequenceDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[float, np.ndarray]:
    if dataset.labels is None:
        raise ValueError("Evaluation dataset must contain labels")

    model.eval()
    loader = DataLoader(TorchSequenceDataset(dataset), batch_size=batch_size, shuffle=False)
    loss_function = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    total_records = 0
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            token_ids = batch["token_ids"].to(device)
            lengths = batch["length"].to(device)
            labels = batch["label"].to(device)
            logits = model(token_ids, lengths)
            total_loss += float(loss_function(logits, labels).item())
            total_records += len(labels)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())

    return total_loss / max(total_records, 1), np.concatenate(probabilities)


def train_one_seed(
    train_ds: SequenceDataset,
    dev_ds: SequenceDataset,
    config: BiGRUConfig,
    *,
    seed: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
) -> tuple[BiGRUClassifier, dict[str, Any], list[dict[str, Any]]]:
    if train_ds.labels is None or dev_ds.labels is None:
        raise ValueError("Train and dev datasets must contain labels")

    set_seed(seed)
    model = BiGRUClassifier(config).to(device)
    if not model.embedding.weight.requires_grad:
        raise RuntimeError("The from-scratch embedding layer must be trainable")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss()

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TorchSequenceDataset(train_ds),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    best_state = None
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_records = 0

        for batch in train_loader:
            token_ids = batch["token_ids"].to(device)
            lengths = batch["length"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(token_ids, lengths)
            loss = loss_function(logits, labels)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += float(loss.item()) * len(labels)
            total_train_records += len(labels)

        train_loss = total_train_loss / max(total_train_records, 1)
        dev_loss, dev_probabilities = evaluate(model, dev_ds, device, batch_size * 2)
        dev_predictions = (dev_probabilities >= 0.5).astype(int)
        dev_metrics = classification_metrics(
            dev_ds.labels, dev_predictions, dev_probabilities
        )
        dev_f1 = dev_metrics["macro_f1"]

        history.append(
            {
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_loss,
                "dev_macro_f1": dev_f1,
                "dev_accuracy": dev_metrics["accuracy"],
                "dev_roc_auc": dev_metrics.get("roc_auc"),
            }
        )

        print(
            f"seed={seed} epoch={epoch:02d} "
            f"train_loss={train_loss:.4f} dev_loss={dev_loss:.4f} "
            f"dev_macro_f1={dev_f1:.4f}"
        )

        improved = dev_f1 > best_f1 + 1e-8 or (
            abs(dev_f1 - best_f1) <= 1e-8 and dev_loss < best_loss
        )
        if improved:
            best_f1 = dev_f1
            best_loss = dev_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        if no_improvement >= patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")

    model.load_state_dict(best_state)
    _, best_dev_probs = evaluate(model, dev_ds, device, batch_size * 2)
    best_dev_preds = (best_dev_probs >= 0.5).astype(int)
    best_dev_metrics = classification_metrics(
        dev_ds.labels, best_dev_preds, best_dev_probs
    )
    result = {
        "best_epoch": best_epoch,
        "best_dev_loss": best_loss,
        "best_dev_metrics": best_dev_metrics,
        "threshold": 0.5,
        "seed": seed,
    }
    return model, result, history


def align_gold(
    dataset: SequenceDataset,
    gold_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    if "record_id" not in gold_df.columns or "label" not in gold_df.columns:
        return np.array([], dtype=int), np.array([], dtype=int)

    gold = gold_df.dropna(subset=["record_id", "label"])
    gold_map = dict(zip(gold["record_id"].astype(str), gold["label"].astype(int)))
    indices = np.array(
        [i for i, record_id in enumerate(dataset.record_id) if str(record_id) in gold_map],
        dtype=int,
    )
    labels = np.array(
        [gold_map[str(dataset.record_id[i])] for i in indices], dtype=int
    )
    return indices, labels


def export_predictions(
    path: Path,
    record_ids: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "record_id": record_ids.astype(str),
            "predicted_label": predictions.astype(int),
            "confidence_score": probabilities.astype(float),
        }
    ).to_csv(path, index=False)


def metric_row(prefix: str, metrics: dict[str, Any] | None) -> dict[str, Any]:
    if metrics is None:
        return {f"{prefix}_macro_f1": None, f"{prefix}_accuracy": None}
    return {
        f"{prefix}_macro_f1": metrics["macro_f1"],
        f"{prefix}_accuracy": metrics["accuracy"],
        f"{prefix}_roc_auc": metrics.get("roc_auc"),
        f"{prefix}_clickbait_precision": metrics["clickbait_precision"],
        f"{prefix}_clickbait_recall": metrics["clickbait_recall"],
        f"{prefix}_clickbait_f1": metrics["clickbait_f1"],
    }


def parse_int_list(raw_value: str, argument_name: str) -> list[int]:
    """Parse a comma-separated list of unique integer seeds."""
    try:
        values = [int(value.strip()) for value in raw_value.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"{argument_name} must contain comma-separated integers") from exc
    if not values:
        raise ValueError(f"{argument_name} must contain at least one integer")
    if len(values) != len(set(values)):
        raise ValueError(f"{argument_name} must not contain duplicate seeds")
    return values


def parse_correction_levels(raw_value: str) -> list[float]:
    """Parse and validate correction levels, then sort them increasingly."""
    try:
        levels = [float(value.strip()) for value in raw_value.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("--levels must be comma-separated fractions such as 0,0.25,0.5,0.75,1") from exc
    if not levels:
        raise ValueError("--levels must contain at least one correction level")
    if any(not 0.0 <= level <= 1.0 for level in levels):
        raise ValueError("Every correction level must be between 0.0 and 1.0")
    if len({round(level, 8) for level in levels}) != len(levels):
        raise ValueError("--levels must not contain duplicate values")
    return sorted(levels)


def find_optimal_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    low: float = 0.20,
    high: float = 0.80,
    steps: int = 61,
) -> tuple[float, float]:
    """Choose a threshold using Dev Macro-F1 only (same policy as P5 BiLSTM)."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.size == 0 or y_true.shape != probabilities.shape:
        raise ValueError("Dev labels and probabilities must be non-empty and have the same shape")
    if len(np.unique(y_true)) < 2:
        raise ValueError("Dev gold must contain both classes to calibrate a threshold")

    best_threshold = 0.5
    best_macro_f1 = -1.0
    for threshold in np.linspace(low, high, steps):
        predictions = (probabilities >= threshold).astype(int)
        score = float(f1_score(y_true, predictions, average="macro", zero_division=0))
        if score > best_macro_f1 + 1e-12 or (
            abs(score - best_macro_f1) <= 1e-12
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_macro_f1 = score
            best_threshold = float(round(threshold, 4))
    return best_threshold, best_macro_f1


def load_validated_subset(
    correction_level: float,
    seed: int,
    subset_versions_path: Path,
) -> pd.DataFrame:
    """Load one subset label version and reject loader fallbacks or incomplete manifests.

    The project loader has a fallback to full-corrected labels when a requested
    (seed, correction_level) is absent. This validation makes scaling fail loudly
    instead of silently training on the wrong labels.
    """
    if not subset_versions_path.exists():
        raise FileNotFoundError(
            f"Subset label versions not found: {subset_versions_path}. "
            "Run scripts/build_label_versions.py first."
        )

    versions = pd.read_csv(subset_versions_path, dtype={"record_id": "string"})
    required_columns = {"record_id", "seed", "correction_level", "label"}
    missing_columns = required_columns - set(versions.columns)
    if missing_columns:
        raise ValueError(
            "subset_label_versions.csv is missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    seed_values = pd.to_numeric(versions["seed"], errors="coerce")
    level_values = pd.to_numeric(versions["correction_level"], errors="coerce")
    mask = (seed_values == seed) & np.isclose(level_values, correction_level)
    expected = versions.loc[mask, ["record_id", "label"]].copy()
    if expected.empty:
        raise ValueError(
            f"No label version found for seed={seed}, correction_level={correction_level:.2f} "
            f"in {subset_versions_path}"
        )

    expected["record_id"] = expected["record_id"].astype(str)
    if expected["record_id"].duplicated().any():
        duplicate_count = int(expected["record_id"].duplicated().sum())
        raise ValueError(
            f"Manifest has {duplicate_count} duplicate record_id values for "
            f"seed={seed}, correction_level={correction_level:.2f}"
        )
    expected["label"] = pd.to_numeric(expected["label"], errors="raise").astype(int)
    if not set(expected["label"].unique()).issubset({0, 1}):
        raise ValueError("Subset labels must contain only 0 and 1")

    # Use the repository's canonical loader, but verify that it returned the
    # exact requested manifest version rather than its fallback version.
    subset_df = load_subset(
        correction_level=correction_level,
        seed=seed,
        subset_versions_path=subset_versions_path,
    ).copy()
    if not {"record_id", "label"}.issubset(subset_df.columns):
        raise ValueError("load_subset() must return record_id and label columns")
    subset_df["record_id"] = subset_df["record_id"].astype(str)
    if subset_df["record_id"].duplicated().any():
        raise ValueError("load_subset() returned duplicate record_id values")

    expected_map = expected.set_index("record_id")["label"].to_dict()
    actual_map = subset_df.set_index("record_id")["label"].astype(int).to_dict()
    if set(actual_map) != set(expected_map):
        missing = len(set(expected_map) - set(actual_map))
        extra = len(set(actual_map) - set(expected_map))
        raise ValueError(
            f"load_subset() record mismatch at level {correction_level:.2f}: "
            f"missing={missing}, extra={extra}"
        )
    if actual_map != expected_map:
        raise ValueError(
            f"load_subset() labels do not match subset_label_versions.csv for "
            f"seed={seed}, correction_level={correction_level:.2f}"
        )

    subset_df["label"] = subset_df["record_id"].map(expected_map).astype(int)
    return subset_df


def run_scaling_ablation(
    sequence_dir: Path,
    dev_ds: SequenceDataset,
    test_seen_ds: SequenceDataset,
    test_unseen_ds: SequenceDataset,
    seen_eval_indices: np.ndarray,
    seen_eval_y: np.ndarray,
    unseen_eval_indices: np.ndarray,
    unseen_eval_y: np.ndarray,
    config: BiGRUConfig,
    *,
    args: argparse.Namespace,
    subset_seeds: list[int],
    train_seeds: list[int],
    levels: list[float],
    device: torch.device,
) -> dict[str, Any]:
    """Train BiGRU on the same 6,400 subset records at 0/25/50/75/100% correction."""
    if len(subset_seeds) != len(train_seeds):
        raise ValueError(
            "--scaling-train-seeds must have the same number of values as --seeds "
            "(one train seed is paired with each subset seed)"
        )
    if dev_ds.labels is None:
        raise ValueError("Dev data must contain human gold labels")
    if len(seen_eval_indices) == 0 or len(unseen_eval_indices) == 0:
        raise ValueError("Both test_seen and test_unseen must have human gold labels")

    versions_path = args.subset_versions_path
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    print(
        "\n=== BiGRU Correction Scaling on Fixed Train Subset ===\n"
        f"Levels: {[int(round(level * 100)) for level in levels]}% | "
        f"Subset seeds: {subset_seeds} | Training seeds: {train_seeds} | Device: {device}"
    )

    run_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    per_run_details: list[dict[str, Any]] = []
    expected_subset_size = args.expected_subset_size
    observed_subset_size: int | None = None

    for subset_seed, train_seed in zip(subset_seeds, train_seeds):
        # Level 0 is the common LLM-only baseline for this subset permutation.
        base_df = load_validated_subset(0.0, subset_seed, versions_path)
        base_df["record_id"] = base_df["record_id"].astype(str)
        base_labels = base_df.set_index("record_id")["label"].astype(int).to_dict()
        base_record_ids = set(base_labels)

        if expected_subset_size > 0 and len(base_record_ids) != expected_subset_size:
            raise ValueError(
                f"Expected {expected_subset_size} subset records for seed={subset_seed}, "
                f"but found {len(base_record_ids)}. Check the split manifest and label versions."
            )
        if observed_subset_size is None:
            observed_subset_size = len(base_record_ids)
        elif len(base_record_ids) != observed_subset_size:
            raise ValueError("Subset size differs across subset seeds; check the label manifest")

        previous_corrected_ids: set[str] = set()

        for level in levels:
            level_percent = int(round(level * 100))
            subset_df = load_validated_subset(level, subset_seed, versions_path)
            subset_df["record_id"] = subset_df["record_id"].astype(str)
            current_ids = set(subset_df["record_id"])
            if current_ids != base_record_ids:
                missing = len(base_record_ids - current_ids)
                extra = len(current_ids - base_record_ids)
                raise ValueError(
                    f"Correction level {level_percent}% changed the record set for seed={subset_seed}: "
                    f"missing={missing}, extra={extra}. Scaling must keep records fixed."
                )

            current_labels = subset_df.set_index("record_id")["label"].astype(int).to_dict()
            corrected_ids = {
                record_id
                for record_id, label in current_labels.items()
                if label != base_labels[record_id]
            }
            if not previous_corrected_ids.issubset(corrected_ids):
                raise ValueError(
                    f"Correction versions are not nested for seed={subset_seed} at "
                    f"{level_percent}%. Rebuild subset_label_versions.csv."
                )
            if level == 0.0 and corrected_ids:
                raise ValueError("The 0% correction version must be identical to the LLM labels")
            n_corrected = len(corrected_ids)
            previous_corrected_ids = corrected_ids

            # The same saved token sequences are reused; only the labels change.
            subset_ds = load_sequence_split(
                "train", sequence_dir=sequence_dir, labels_df=subset_df
            )
            if subset_ds.labels is None or len(subset_ds) != len(base_record_ids):
                raise ValueError(
                    f"Could not align all {len(base_record_ids)} subset labels with P5 sequences "
                    f"at correction level {level_percent}%"
                )
            if (
                subset_ds.token_ids.ndim != 2
                or subset_ds.token_ids.shape[1] != dev_ds.token_ids.shape[1]
            ):
                raise ValueError(
                    f"Subset token sequences have an unexpected shape at level {level_percent}%"
                )
            if subset_ds.token_ids.size and int(subset_ds.token_ids.max()) >= config.vocab_size:
                raise ValueError(
                    f"Subset contains a token ID outside the P5 vocabulary at level {level_percent}%"
                )
            if set(map(str, subset_ds.record_id)) != base_record_ids:
                raise ValueError(
                    f"P5 sequence IDs do not match the fixed subset at level {level_percent}%"
                )
            if not set(np.unique(subset_ds.labels).tolist()).issubset({0, 1}):
                raise ValueError("Training labels must contain only 0 and 1")
            if len(np.unique(subset_ds.labels)) < 2:
                raise ValueError(
                    f"Subset at correction level {level_percent}% contains only one class"
                )

            model_id = f"bigru_lvl{level_percent}_s{subset_seed}"
            checkpoint_path = args.models_dir / f"{model_id}.pt"
            print(
                f"\n--- {level_percent:3d}% correction | corrected={n_corrected} | "
                f"subset_seed={subset_seed} | train_seed={train_seed} ---"
            )

            start_time = time.time()
            model, train_result, history = train_one_seed(
                subset_ds,
                dev_ds,
                config,
                seed=train_seed,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                patience=args.patience,
            )
            elapsed = time.time() - start_time

            for entry in history:
                log_rows.append(
                    {
                        "correction_level": level,
                        "correction_level_percent": level_percent,
                        "n_corrected": n_corrected,
                        "subset_seed": subset_seed,
                        "train_seed": train_seed,
                        **entry,
                    }
                )

            # Calibrate the decision threshold on Dev only, matching P5's scaling policy.
            dev_probabilities = predict_probabilities(
                model, dev_ds, device, batch_size=args.batch_size * 2
            )
            threshold, _ = find_optimal_threshold(dev_ds.labels, dev_probabilities)
            dev_predictions = (dev_probabilities >= threshold).astype(int)
            dev_metrics = classification_metrics(
                dev_ds.labels, dev_predictions, dev_probabilities
            )

            seen_probabilities = predict_probabilities(model, test_seen_ds, device)
            unseen_probabilities = predict_probabilities(model, test_unseen_ds, device)
            seen_predictions = (seen_probabilities >= threshold).astype(int)
            unseen_predictions = (unseen_probabilities >= threshold).astype(int)

            seen_metrics = classification_metrics(
                seen_eval_y,
                seen_predictions[seen_eval_indices],
                seen_probabilities[seen_eval_indices],
            )
            unseen_metrics = classification_metrics(
                unseen_eval_y,
                unseen_predictions[unseen_eval_indices],
                unseen_probabilities[unseen_eval_indices],
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": config.to_dict(),
                    "seed": train_seed,
                    "subset_seed": subset_seed,
                    "train_seed": train_seed,
                    "correction_level": level,
                    "correction_level_percent": level_percent,
                    "n_corrected": n_corrected,
                    "best_epoch": train_result["best_epoch"],
                    "threshold": threshold,
                    "threshold_policy": "dev_macro_f1_optimal_0.20_to_0.80",
                    "embedding_initialization": "random_normal_std_0.05_trainable",
                    "best_dev_metrics": dev_metrics,
                    "dev_metrics_at_threshold_0_5": train_result["best_dev_metrics"],
                },
                checkpoint_path,
            )

            seen_path = args.predictions_dir / f"{model_id}_test_seen.csv"
            unseen_path = args.predictions_dir / f"{model_id}_test_unseen.csv"
            export_predictions(
                seen_path, test_seen_ds.record_id, seen_predictions, seen_probabilities
            )
            export_predictions(
                unseen_path, test_unseen_ds.record_id, unseen_predictions, unseen_probabilities
            )

            print(
                f"  DONE ({elapsed:.1f}s) | epoch={train_result['best_epoch']} | "
                f"threshold={threshold:.2f} | Dev F1={dev_metrics['macro_f1']:.4f} | "
                f"Seen F1={seen_metrics['macro_f1']:.4f} | "
                f"Unseen F1={unseen_metrics['macro_f1']:.4f}"
            )

            def relative_path(path: Path) -> str:
                try:
                    return str(path.relative_to(ROOT))
                except ValueError:
                    return str(path)

            run_rows.append(
                {
                    "model": "BiGRU_random_trainable_embeddings",
                    "correction_level": level,
                    "correction_level_percent": level_percent,
                    "n_corrected": n_corrected,
                    "subset_records": len(subset_ds),
                    "subset_seed": subset_seed,
                    "train_seed": train_seed,
                    "seed": subset_seed,
                    "best_epoch": train_result["best_epoch"],
                    "optimal_threshold": threshold,
                    "fit_time_sec": round(elapsed, 2),
                    "macro_f1": round(dev_metrics["macro_f1"], 6),
                    "accuracy": round(dev_metrics["accuracy"], 6),
                    "clickbait_precision": round(dev_metrics["clickbait_precision"], 6),
                    "clickbait_recall": round(dev_metrics["clickbait_recall"], 6),
                    "clickbait_f1": round(dev_metrics["clickbait_f1"], 6),
                    "test_seen_macro_f1": round(seen_metrics["macro_f1"], 6),
                    "test_seen_accuracy": round(seen_metrics["accuracy"], 6),
                    "test_seen_clickbait_f1": round(seen_metrics["clickbait_f1"], 6),
                    "test_unseen_macro_f1": round(unseen_metrics["macro_f1"], 6),
                    "test_unseen_accuracy": round(unseen_metrics["accuracy"], 6),
                    "test_unseen_clickbait_f1": round(unseen_metrics["clickbait_f1"], 6),
                    "checkpoint": relative_path(checkpoint_path),
                    "test_seen_preds": relative_path(seen_path),
                    "test_unseen_preds": relative_path(unseen_path),
                }
            )
            per_run_details.append(
                {
                    "correction_level": level,
                    "correction_level_percent": level_percent,
                    "n_corrected": n_corrected,
                    "subset_records": len(subset_ds),
                    "subset_seed": subset_seed,
                    "train_seed": train_seed,
                    "best_epoch": train_result["best_epoch"],
                    "optimal_threshold": threshold,
                    "elapsed_seconds": round(elapsed, 2),
                    "checkpoint": relative_path(checkpoint_path),
                    "dev": dev_metrics,
                    "dev_at_threshold_0_5": train_result["best_dev_metrics"],
                    "test_seen": seen_metrics,
                    "test_unseen": unseen_metrics,
                }
            )

    df_runs = pd.DataFrame(run_rows)
    runs_path = args.reports_dir / "bigru_scaling_runs.csv"
    df_runs.to_csv(runs_path, index=False)
    logs_path = args.reports_dir / "bigru_scaling_logs.csv"
    pd.DataFrame(log_rows).to_csv(logs_path, index=False)

    metric_columns = [
        "macro_f1",
        "accuracy",
        "clickbait_f1",
        "test_seen_macro_f1",
        "test_seen_accuracy",
        "test_seen_clickbait_f1",
        "test_unseen_macro_f1",
        "test_unseen_accuracy",
        "test_unseen_clickbait_f1",
    ]
    summary_rows: list[dict[str, Any]] = []
    for level, group in df_runs.groupby("correction_level", sort=True):
        row: dict[str, Any] = {
            "model": "BiGRU_random_trainable_embeddings",
            "correction_level": float(level),
            "correction_level_percent": int(round(float(level) * 100)),
            "n_corrected": int(round(float(group["n_corrected"].mean()))),
            "subset_records": int(round(float(group["subset_records"].mean()))),
            "n_seeds": int(len(group)),
        }
        ddof = 1 if len(group) > 1 else 0
        for column in metric_columns:
            values = group[column].astype(float)
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std"] = float(values.std(ddof=ddof))
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = args.reports_dir / "bigru_scaling_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    summary_payload = {
        "model": "BiGRU with embeddings trained from scratch",
        "embedding_initialization": "random normal(mean=0, std=0.05)",
        "embedding_trainable": True,
        "preprocessing_source": "P5 feature/preprocessing_dl",
        "preprocessor_file": str(sequence_dir / "preprocessor.json"),
        "subset_records": observed_subset_size,
        "expected_subset_size_check": expected_subset_size,
        "correction_levels": levels,
        "subset_seeds": subset_seeds,
        "training_seeds": train_seeds,
        "threshold_policy": "per_run_dev_macro_f1_optimal_0.20_to_0.80",
        "model_config": config.to_dict(),
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "early_stopping_metric": "dev_macro_f1_at_threshold_0.5",
        },
        "summary_by_level": summary_rows,
        "per_run": per_run_details,
        "outputs": {
            "runs_csv": str(runs_path),
            "logs_csv": str(logs_path),
            "summary_csv": str(summary_path),
        },
    }
    summary_json_path = args.reports_dir / "bigru_scaling_summary.json"
    summary_json_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== BiGRU Correction Scaling Summary (mean ± std across seeds) ===")
    for row in summary_rows:
        print(
            f"  {row['correction_level_percent']:3d}% | corrected={row['n_corrected']:4d} | "
            f"Dev F1={row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} | "
            f"Seen F1={row['test_seen_macro_f1_mean']:.4f} ± "
            f"{row['test_seen_macro_f1_std']:.4f} | "
            f"Unseen F1={row['test_unseen_macro_f1_mean']:.4f} ± "
            f"{row['test_unseen_macro_f1_std']:.4f}"
        )
    print(f"Saved scaling runs: {runs_path}")
    print(f"Saved scaling logs: {logs_path}")
    print(f"Saved scaling summary: {summary_json_path}")
    return summary_payload


def run(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    sequence_dir = args.sequence_dir

    preprocessor_path = sequence_dir / "preprocessor.json"
    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"P5 preprocessor not found: {preprocessor_path}. "
            "Run the sequence preprocessing step first."
        )
    preprocessor_info = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    token_to_id = preprocessor_info.get("token_to_id")
    if not isinstance(token_to_id, dict):
        raise ValueError("P5 preprocessor.json must contain a token_to_id dictionary")
    if token_to_id.get("<pad>") != 0 or token_to_id.get("<unk>") != 1:
        raise ValueError("P5 vocabulary must use <pad>=0 and <unk>=1")
    vocabulary_ids = sorted(int(value) for value in token_to_id.values())
    if vocabulary_ids != list(range(len(token_to_id))):
        raise ValueError("P5 vocabulary IDs must be contiguous from 0")
    vocab_size = len(token_to_id)
    max_sequence_length = int(preprocessor_info["max_length"])

    config = BiGRUConfig(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
    )

    # Dev and test labels are human gold. They are never changed by correction scaling.
    df_dev = load_dev(include_gold=True)
    df_test_seen_gold = load_test(kind="seen", include_gold=True)
    df_test_unseen_gold = load_test(kind="unseen", include_gold=True)
    dev_ds = load_sequence_split("dev", sequence_dir=sequence_dir, labels_df=df_dev)
    test_seen_ds = load_sequence_split("test_seen", sequence_dir=sequence_dir)
    test_unseen_ds = load_sequence_split("test_unseen", sequence_dir=sequence_dir)

    # The full 20k training data is loaded only for the original full-train run.
    train_ds = None
    if args.mode == "full":
        df_train = load_train_set(variant=args.train_variant)
        train_ds = load_sequence_split(
            "train", sequence_dir=sequence_dir, labels_df=df_train
        )

    split_datasets = [
        ("dev", dev_ds),
        ("test_seen", test_seen_ds),
        ("test_unseen", test_unseen_ds),
    ]
    if train_ds is not None:
        split_datasets.insert(0, ("train", train_ds))

    for split_name, split_ds in split_datasets:
        if split_ds.token_ids.ndim != 2 or split_ds.token_ids.shape[1] != max_sequence_length:
            raise ValueError(
                f"{split_name} token_ids do not match P5 max_length={max_sequence_length}"
            )
        if split_ds.token_ids.size and int(split_ds.token_ids.max()) >= vocab_size:
            raise ValueError(f"{split_name} contains a token ID outside P5's vocabulary")

    if dev_ds.labels is None:
        raise ValueError("Dev split has no human gold labels")
    seen_indices, seen_labels = align_gold(test_seen_ds, df_test_seen_gold)
    unseen_indices, unseen_labels = align_gold(test_unseen_ds, df_test_unseen_gold)

    print(f"Device: {device}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Embedding: random initialization, trainable, dimension={args.embedding_dim}")
    if train_ds is not None:
        print(
            f"Records: train={len(train_ds)}, dev_gold={len(dev_ds)}, "
            f"test_seen={len(test_seen_ds)}, test_unseen={len(test_unseen_ds)}"
        )
    else:
        print(
            f"Scaling mode records: dev_gold={len(dev_ds)}, "
            f"test_seen={len(test_seen_ds)}, test_unseen={len(test_unseen_ds)}"
        )

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "scaling":
        subset_seeds = parse_int_list(args.seeds, "--seeds")
        train_seeds = parse_int_list(args.scaling_train_seeds, "--scaling-train-seeds")
        levels = parse_correction_levels(args.levels)
        run_scaling_ablation(
            sequence_dir,
            dev_ds,
            test_seen_ds,
            test_unseen_ds,
            seen_indices,
            seen_labels,
            unseen_indices,
            unseen_labels,
            config,
            args=args,
            subset_seeds=subset_seeds,
            train_seeds=train_seeds,
            levels=levels,
            device=device,
        )
        return

    if train_ds is None:
        raise RuntimeError("Full training dataset was not loaded")

    seeds = parse_int_list(args.seeds, "--seeds")
    run_details = []
    run_rows = []
    log_rows = []

    for seed_index, seed in enumerate(seeds):
        start = time.time()
        model, result, history = train_one_seed(
            train_ds,
            dev_ds,
            config,
            seed=seed,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            patience=args.patience,
        )
        elapsed = time.time() - start
        log_rows.extend(history)

        checkpoint_path = args.models_dir / f"bigru_scratch_full_train_s{seed}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": config.to_dict(),
                "seed": seed,
                "best_epoch": result["best_epoch"],
                "threshold": 0.5,
                "embedding_initialization": "random_normal_std_0.05_trainable",
                "best_dev_metrics": result["best_dev_metrics"],
            },
            checkpoint_path,
        )

        seen_probabilities = predict_probabilities(model, test_seen_ds, device)
        unseen_probabilities = predict_probabilities(model, test_unseen_ds, device)
        seen_predictions = (seen_probabilities >= 0.5).astype(int)
        unseen_predictions = (unseen_probabilities >= 0.5).astype(int)

        seen_metrics = None
        unseen_metrics = None
        if len(seen_indices):
            seen_metrics = classification_metrics(
                seen_labels,
                seen_predictions[seen_indices],
                seen_probabilities[seen_indices],
            )
        if len(unseen_indices):
            unseen_metrics = classification_metrics(
                unseen_labels,
                unseen_predictions[unseen_indices],
                unseen_probabilities[unseen_indices],
            )

        seen_path = args.predictions_dir / f"bigru_scratch_full_train_s{seed}_test_seen.csv"
        unseen_path = args.predictions_dir / f"bigru_scratch_full_train_s{seed}_test_unseen.csv"
        export_predictions(seen_path, test_seen_ds.record_id, seen_predictions, seen_probabilities)
        export_predictions(unseen_path, test_unseen_ds.record_id, unseen_predictions, unseen_probabilities)

        if seed_index == 0:
            export_predictions(
                args.predictions_dir / "bigru_scratch_full_train_test_seen.csv",
                test_seen_ds.record_id,
                seen_predictions,
                seen_probabilities,
            )
            export_predictions(
                args.predictions_dir / "bigru_scratch_full_train_test_unseen.csv",
                test_unseen_ds.record_id,
                unseen_predictions,
                unseen_probabilities,
            )

        print(
            f"Finished seed {seed}: best_epoch={result['best_epoch']}, "
            f"dev_macro_f1={result['best_dev_metrics']['macro_f1']:.4f}, "
            f"elapsed={elapsed:.1f}s"
        )
        if seen_metrics is not None:
            print(f"  test_seen_macro_f1={seen_metrics['macro_f1']:.4f}")
        if unseen_metrics is not None:
            print(f"  test_unseen_macro_f1={unseen_metrics['macro_f1']:.4f}")

        detail = {
            "seed": seed,
            "best_epoch": result["best_epoch"],
            "elapsed_seconds": round(elapsed, 2),
            "checkpoint": str(checkpoint_path.relative_to(ROOT))
            if checkpoint_path.is_relative_to(ROOT)
            else str(checkpoint_path),
            "dev": result["best_dev_metrics"],
            "test_seen_gold_records": len(seen_indices),
            "test_seen": seen_metrics,
            "test_unseen_gold_records": len(unseen_indices),
            "test_unseen": unseen_metrics,
        }
        run_details.append(detail)
        row = {
            "model": "BiGRU_random_trainable_embeddings",
            "seed": seed,
            "best_epoch": result["best_epoch"],
            "train_time_sec": round(elapsed, 2),
            **metric_row("dev", result["best_dev_metrics"]),
            **metric_row("test_seen", seen_metrics),
            **metric_row("test_unseen", unseen_metrics),
        }
        run_rows.append(row)

    summary = {
        "model": "BiGRU with embeddings trained from scratch",
        "embedding_initialization": "random normal(mean=0, std=0.05)",
        "embedding_trainable": True,
        "preprocessing_source": "P5 feature/preprocessing_dl",
        "preprocessor_file": str((sequence_dir / "preprocessor.json")),
        "vocabulary_size": vocab_size,
        "sequence_length": max_sequence_length,
        "train_variant": args.train_variant,
        "seeds": seeds,
        "model_config": config.to_dict(),
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "threshold": 0.5,
            "early_stopping_metric": "dev_macro_f1",
        },
        "records": {
            "train": len(train_ds),
            "dev_gold": len(dev_ds),
            "test_seen": len(test_seen_ds),
            "test_unseen": len(test_unseen_ds),
        },
        "per_seed": run_details,
    }

    pd.DataFrame(log_rows).to_csv(args.reports_dir / "bigru_training_logs.csv", index=False)
    pd.DataFrame(run_rows).to_csv(args.reports_dir / "bigru_runs.csv", index=False)
    (args.reports_dir / "bigru_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Saved summary: {args.reports_dir / 'bigru_summary.json'}")
    print(f"Saved predictions in: {args.predictions_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train BiGRU with P5 tokenization and a trainable embedding layer, "
            "or run the 0/25/50/75/100% correction-scaling experiment."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["full", "scaling"],
        default="full",
        help="'full' trains on all 20k corrected records; 'scaling' trains on the fixed 6.4k subset at five correction levels.",
    )
    parser.add_argument("--sequence-dir", type=Path, default=ROOT / "data/processed/sequence")
    parser.add_argument(
        "--train-variant", choices=["full_corrected", "llm_raw"], default="full_corrected"
    )
    parser.add_argument(
        "--subset-versions-path",
        type=Path,
        default=ROOT / "data/manifests/subset_label_versions.csv",
        help="P4 label-version manifest used only by --mode scaling.",
    )
    parser.add_argument(
        "--expected-subset-size",
        type=int,
        default=6400,
        help="Expected number of fixed training-subset records. Set 0 to disable this size check.",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated correction levels for scaling.",
    )
    parser.add_argument(
        "--scaling-train-seeds",
        type=str,
        default="101,202,303",
        help="Training seeds paired one-to-one with --seeds in scaling mode.",
    )
    parser.add_argument("--embedding-dim", type=int, default=300)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--seeds",
        type=str,
        default="2026,42,123",
        help="Full-training seeds in full mode; nested correction-order seeds in scaling mode.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models/bigru")
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "predictions")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports/dl")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
