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

from ds_project.correction.loader import load_dev, load_test, load_train_set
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


def run(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    sequence_dir = args.sequence_dir


    preprocessor_info = json.loads(
        (sequence_dir / "preprocessor.json").read_text(encoding="utf-8")
    )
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

    df_train = load_train_set(variant=args.train_variant)
    df_dev = load_dev(include_gold=True)
    df_test_seen_gold = load_test(kind="seen", include_gold=True)
    df_test_unseen_gold = load_test(kind="unseen", include_gold=True)

    train_ds = load_sequence_split("train", sequence_dir=sequence_dir, labels_df=df_train)
    dev_ds = load_sequence_split("dev", sequence_dir=sequence_dir, labels_df=df_dev)
    test_seen_ds = load_sequence_split("test_seen", sequence_dir=sequence_dir)
    test_unseen_ds = load_sequence_split("test_unseen", sequence_dir=sequence_dir)

    for split_name, split_ds in (
        ("train", train_ds),
        ("dev", dev_ds),
        ("test_seen", test_seen_ds),
        ("test_unseen", test_unseen_ds),
    ):
        if split_ds.token_ids.ndim != 2 or split_ds.token_ids.shape[1] != max_sequence_length:
            raise ValueError(
                f"{split_name} token_ids do not match P5 max_length={max_sequence_length}"
            )
        if split_ds.token_ids.size and int(split_ds.token_ids.max()) >= vocab_size:
            raise ValueError(f"{split_name} contains a token ID outside P5's vocabulary")

    print(f"Device: {device}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Embedding: random initialization, trainable, dimension={args.embedding_dim}")
    print(
        f"Records: train={len(train_ds)}, dev_gold={len(dev_ds)}, "
        f"test_seen={len(test_seen_ds)}, test_unseen={len(test_unseen_ds)}"
    )

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    run_details = []
    run_rows = []
    log_rows = []
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")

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

        seen_indices, seen_labels = align_gold(test_seen_ds, df_test_seen_gold)
        unseen_indices, unseen_labels = align_gold(test_unseen_ds, df_test_unseen_gold)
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
        description="Train BiGRU using P5 tokenization and vocabulary, with embeddings learned from scratch."
    )
    parser.add_argument("--sequence-dir", type=Path, default=ROOT / "data/processed/sequence")
    parser.add_argument(
        "--train-variant", choices=["full_corrected", "llm_raw"], default="full_corrected"
    )
    parser.add_argument("--embedding-dim", type=int, default=300)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="2026,42,123")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models/bigru")
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "predictions")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports/dl")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
