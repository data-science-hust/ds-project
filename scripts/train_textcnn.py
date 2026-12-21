from __future__ import annotations

import argparse
import json
import sys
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

from ds_project.correction.loader import (
    load_dev,
    load_subset,
    load_test,
    load_train_set,
)
from ds_project.modeling.sequence import SequenceDataset, load_sequence_split
from ds_project.modeling.textcnn import (
    TextCNNClassifier,
    TextCNNConfig,
    TextCNNTrainConfig,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
)


class TorchSequenceDataset(Dataset):
    def __init__(self, dataset: SequenceDataset) -> None:
        self.token_ids = torch.as_tensor(dataset.token_ids, dtype=torch.long)
        self.lengths = torch.as_tensor(dataset.lengths, dtype=torch.long)
        self.labels = (
            torch.as_tensor(dataset.labels, dtype=torch.float32)
            if dataset.labels is not None
            else None
        )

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


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    precision = precision_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    class_f1 = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "non_clickbait_precision": float(precision[0]),
        "non_clickbait_recall": float(recall[0]),
        "non_clickbait_f1": float(class_f1[0]),
        "clickbait_precision": float(precision[1]),
        "clickbait_recall": float(recall[1]),
        "clickbait_f1": float(class_f1[1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "support_non_clickbait": int((y_true == 0).sum()),
        "support_clickbait": int((y_true == 1).sum()),
    }
    if probabilities is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        metrics["pr_auc"] = float(average_precision_score(y_true, probabilities))
    return metrics


@torch.no_grad()
def predict_probabilities(
    model: TextCNNClassifier,
    dataset: SequenceDataset,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(TorchSequenceDataset(dataset), batch_size=batch_size, shuffle=False)
    probabilities = []
    for batch in loader:
        logits = model(
            batch["token_ids"].to(device),
            batch["length"].to(device),
        )
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    if not probabilities:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(probabilities).astype(np.float32)


def find_optimal_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    low: float = 0.20,
    high: float = 0.80,
    steps: int = 61,
) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics: dict[str, float] = {}
    for threshold in np.linspace(low, high, steps):
        threshold = float(threshold)
        preds = (probabilities >= threshold).astype(int)
        metrics = compute_metrics(y_true, preds, probabilities)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_threshold = threshold
            best_metrics = metrics
    return best_threshold, best_metrics


def build_optimizer(
    model: TextCNNClassifier,
    train_config: TextCNNTrainConfig,
    embeddings_unfrozen: bool,
) -> torch.optim.Optimizer:
    embedding_parameters = [model.embedding.weight]
    embedding_ids = {id(parameter) for parameter in embedding_parameters}
    head_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in embedding_ids and parameter.requires_grad
    ]
    parameter_groups = [{"params": head_parameters, "weight_decay": train_config.weight_decay}]
    if embeddings_unfrozen and not model.config.freeze_embeddings:
        parameter_groups.append(
            {
                "params": embedding_parameters,
                "lr": train_config.learning_rate * train_config.embedding_lr_scale,
                "weight_decay": train_config.embedding_weight_decay,
            }
        )
    return torch.optim.AdamW(parameter_groups, lr=train_config.learning_rate)


def train_one_seed(
    train_dataset: SequenceDataset,
    dev_dataset: SequenceDataset,
    model_config: TextCNNConfig,
    train_config: TextCNNTrainConfig,
    *,
    embedding_matrix: np.ndarray,
    seed: int,
    device: torch.device,
    fixed_threshold: float | None = None,
    verbose: bool = True,
) -> tuple[TextCNNClassifier, dict[str, Any], dict[str, torch.Tensor], list[dict[str, Any]]]:
    set_seed(seed)
    model = TextCNNClassifier(model_config, embedding_matrix=embedding_matrix).to(device)
    gradual_unfreeze = (
        not model_config.freeze_embeddings and train_config.freeze_epochs > 0
    )
    if gradual_unfreeze:
        model.embedding.weight.requires_grad = False

    embeddings_unfrozen = not gradual_unfreeze
    optimizer = build_optimizer(model, train_config, embeddings_unfrozen)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=train_config.lr_patience,
    )

    loss_function = nn.BCEWithLogitsLoss()
    dev_loss_function = nn.BCEWithLogitsLoss()

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TorchSequenceDataset(train_dataset),
        batch_size=train_config.batch_size,
        shuffle=True,
        generator=generator,
    )
    dev_loader = DataLoader(
        TorchSequenceDataset(dev_dataset),
        batch_size=max(train_config.batch_size * 2, 128),
        shuffle=False,
    )

    y_dev = dev_dataset.labels.astype(int)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_score = -1.0
    no_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, train_config.epochs + 1):
        if gradual_unfreeze and not embeddings_unfrozen and epoch == train_config.freeze_epochs + 1:
            model.embedding.weight.requires_grad = True
            embeddings_unfrozen = True
            optimizer.add_param_group(
                {
                    "params": [model.embedding.weight],
                    "lr": train_config.learning_rate * train_config.embedding_lr_scale,
                    "weight_decay": train_config.embedding_weight_decay,
                }
            )
            no_improvement = 0
            if verbose:
                print(f"  Unfroze pretrained embeddings at epoch {epoch}")

        model.train()
        train_loss = 0.0
        train_records = 0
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
            train_loss += float(loss.item()) * len(labels)
            train_records += len(labels)

        dev_probabilities = []
        dev_loss = 0.0
        dev_records = 0
        model.eval()
        with torch.no_grad():
            for batch in dev_loader:
                token_ids = batch["token_ids"].to(device)
                lengths = batch["length"].to(device)
                labels = batch["label"].to(device)
                logits = model(token_ids, lengths)
                dev_loss += float(dev_loss_function(logits, labels).item()) * len(labels)
                dev_records += len(labels)
                dev_probabilities.append(torch.sigmoid(logits).cpu().numpy())

        probabilities = np.concatenate(dev_probabilities)
        threshold, threshold_metrics = find_optimal_threshold(y_dev, probabilities)
        epoch_threshold = fixed_threshold if fixed_threshold is not None else threshold
        preds = (probabilities >= epoch_threshold).astype(int)
        metrics = compute_metrics(y_dev, preds, probabilities)
        epoch_score = metrics["macro_f1"]
        scheduler.step(epoch_score)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss / max(train_records, 1),
                "dev_loss": dev_loss / max(dev_records, 1),
                "dev_macro_f1": epoch_score,
                "optimal_threshold": threshold,
            }
        )
        if verbose:
            print(
                f"  Epoch {epoch:02d}: train_loss={train_loss / max(train_records, 1):.4f} "
                f"dev_macro_f1={epoch_score:.4f}"
            )

        if epoch_score > best_score + 1e-6:
            best_score = epoch_score
            best_epoch = epoch
            no_improvement = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            no_improvement += 1
        if no_improvement >= train_config.patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("TextCNN training did not produce a model state")
    model.load_state_dict(best_state)
    model.eval()

    dev_probabilities = predict_probabilities(model, dev_dataset, device)
    if fixed_threshold is not None:
        optimal_threshold = fixed_threshold
    else:
        optimal_threshold, _ = find_optimal_threshold(y_dev, dev_probabilities)
    dev_metrics = compute_metrics(
        y_dev,
        (dev_probabilities >= optimal_threshold).astype(int),
        dev_probabilities,
    )
    return model, dev_metrics, best_state, history


def scaled_train_dataset(
    full_train_dataset: SequenceDataset,
    correction_level: float,
    seed: int,
) -> SequenceDataset:
    subset = load_subset(correction_level=correction_level, seed=seed)
    subset_ids = subset["record_id"].astype(str)
    subset_map = dict(zip(subset_ids, subset["label"].astype(int)))
    ids = full_train_dataset.record_id.astype(str)
    if len(subset_map) != len(subset) or len(set(ids)) != len(ids):
        raise ValueError("Duplicate record IDs in subset or sequence data")
    mask = np.fromiter((record_id in subset_map for record_id in ids), dtype=bool, count=len(ids))
    if int(mask.sum()) != len(subset):
        raise ValueError("Not all subset records have training sequences")
    return SequenceDataset(
        record_id=full_train_dataset.record_id[mask].copy(),
        token_ids=full_train_dataset.token_ids[mask],
        lengths=full_train_dataset.lengths[mask],
        labels=np.array([subset_map[record_id] for record_id in ids[mask]], dtype=np.int64),
    )

def evaluate_and_write_predictions(
    model: TextCNNClassifier,
    test_dataset: SequenceDataset,
    device: torch.device,
    threshold: float,
    output_path: Path,
) -> dict[str, Any]:
    probabilities = predict_probabilities(model, test_dataset, device)
    preds = (probabilities >= threshold).astype(int)
    record_ids = test_dataset.record_id
    pd.DataFrame(
        {
            "record_id": record_ids,
            "probability": probabilities,
            "predicted_label": preds,
        }
    ).to_csv(output_path, index=False, encoding="utf-8-sig")

    if test_dataset.labels is None:
        return {}
    return compute_metrics(test_dataset.labels.astype(int), preds, probabilities)


def aggregate_existing_scaling(
    *,
    levels: list[float],
    seeds: list[int],
    sequence_dir: Path,
    models_dir: Path,
    preds_dir: Path,
    reports_dir: Path,
    device: torch.device,
) -> None:
    dev_dataset = load_sequence_split(
        "dev",
        sequence_dir,
        labels_df=load_dev(include_gold=True),
    )
    test_seen_dataset = load_sequence_split(
        "test_seen",
        sequence_dir,
        labels_df=load_test("seen", include_gold=True),
    )
    test_unseen_dataset = load_sequence_split(
        "test_unseen",
        sequence_dir,
        labels_df=load_test("unseen", include_gold=True),
    )

    rows = []
    for level in levels:
        level_name = f"lvl{int(level * 100)}"
        for seed in seeds:
            checkpoint = models_dir / f"textcnn_{level_name}_s{seed}.pt"
            if not checkpoint.exists():
                print(f"Skipping missing checkpoint: {checkpoint}")
                continue

            model, payload = load_checkpoint(checkpoint, device=device)
            threshold = float(payload["optimal_threshold"])

            dev_probs = predict_probabilities(model, dev_dataset, device)
            dev_metrics = compute_metrics(
                dev_dataset.labels.astype(int),
                (dev_probs >= threshold).astype(int),
                dev_probs,
            )
            seen_probs = predict_probabilities(model, test_seen_dataset, device)
            seen_metrics = compute_metrics(
                test_seen_dataset.labels.astype(int),
                (seen_probs >= threshold).astype(int),
                seen_probs,
            )
            unseen_probs = predict_probabilities(model, test_unseen_dataset, device)
            unseen_metrics = compute_metrics(
                test_unseen_dataset.labels.astype(int),
                (unseen_probs >= threshold).astype(int),
                unseen_probs,
            )

            rows.append(
                {
                    "correction_level": level,
                    "seed": seed,
                    "threshold": threshold,
                    "dev_macro_f1": dev_metrics["macro_f1"],
                    "test_seen_macro_f1": seen_metrics["macro_f1"],
                    "test_unseen_macro_f1": unseen_metrics["macro_f1"],
                    "checkpoint": str(checkpoint),
                }
            )

            pd.DataFrame(
                {
                    "record_id": test_seen_dataset.record_id,
                    "probability": seen_probs,
                    "predicted_label": (seen_probs >= threshold).astype(int),
                }
            ).to_csv(
                preds_dir / f"textcnn_{level_name}_test_seen.csv",
                index=False,
                encoding="utf-8-sig",
            )
            pd.DataFrame(
                {
                    "record_id": test_unseen_dataset.record_id,
                    "probability": unseen_probs,
                    "predicted_label": (unseen_probs >= threshold).astype(int),
                }
            ).to_csv(
                preds_dir / f"textcnn_{level_name}_test_unseen.csv",
                index=False,
                encoding="utf-8-sig",
            )

    if not rows:
        raise FileNotFoundError("No TextCNN scaling checkpoints were found")

    runs = pd.DataFrame(rows)
    runs.to_csv(reports_dir / "textcnn_scaling_runs.csv", index=False)

    summary_rows = []
    for level, group in runs.groupby("correction_level"):
        summary_rows.append(
            {
                "correction_level": float(level),
                "seeds": int(len(group)),
                "dev_macro_f1_mean": float(group["dev_macro_f1"].mean()),
                "dev_macro_f1_std": float(group["dev_macro_f1"].std(ddof=0)),
                "test_seen_macro_f1_mean": float(group["test_seen_macro_f1"].mean()),
                "test_seen_macro_f1_std": float(group["test_seen_macro_f1"].std(ddof=0)),
                "test_unseen_macro_f1_mean": float(group["test_unseen_macro_f1"].mean()),
                "test_unseen_macro_f1_std": float(group["test_unseen_macro_f1"].std(ddof=0)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(reports_dir / "textcnn_scaling_summary.csv", index=False)
    (reports_dir / "textcnn_scaling_summary.json").write_text(
        json.dumps(
            {
                "model": "TextCNN+PhoW2V",
                "levels": [float(level) for level in levels],
                "seeds": seeds,
                "runs": rows,
                "aggregate": summary_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved TextCNN scaling reports to {reports_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune, train, and evaluate TextCNN.")
    parser.add_argument("--mode", choices=["all", "train", "scaling"], default="all")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Aggregate existing TextCNN scaling checkpoints without retraining.",
    )
    parser.add_argument("--sequence-dir", type=Path, default=ROOT / "data/processed/sequence")
    parser.add_argument("--train-variant", choices=["full_corrected", "llm_raw"], default="full_corrected")
    parser.add_argument("--kernels", type=str, default="2,3,4,5")
    parser.add_argument("--filters", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=300)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--seeds", type=str, default="2026,42,123")
    parser.add_argument("--levels", type=str, default="0.0,0.25,0.5,0.75,1.0")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models/textcnn")
    parser.add_argument("--preds-dir", type=Path, default=ROOT / "predictions")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports/dl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.preds_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        levels = [
            float(value.strip())
            for value in args.levels.split(",")
            if value.strip()
        ]
        seeds = [
            int(value.strip())
            for value in args.seeds.split(",")
            if value.strip()
        ]
        aggregate_existing_scaling(
            levels=levels,
            seeds=seeds,
            sequence_dir=args.sequence_dir,
            models_dir=args.models_dir,
            preds_dir=args.preds_dir,
            reports_dir=args.reports_dir,
            device=device,
        )
        return

    embedding_path = args.sequence_dir / "embedding_matrix.npy"
    if not embedding_path.exists():
        raise FileNotFoundError(f"PhoW2V embedding matrix not found: {embedding_path}")
    embedding_matrix = np.load(embedding_path).astype(np.float32)

    df_train = load_train_set(variant=args.train_variant)
    df_dev = load_dev(include_gold=True)
    full_train_dataset = load_sequence_split("train", args.sequence_dir, labels_df=df_train)
    dev_dataset = load_sequence_split("dev", args.sequence_dir, labels_df=df_dev)
    test_seen_dataset = load_sequence_split(
        "test_seen",
        args.sequence_dir,
        labels_df=load_test("seen", include_gold=True),
    )
    test_unseen_dataset = load_sequence_split(
        "test_unseen",
        args.sequence_dir,
        labels_df=load_test("unseen", include_gold=True),
    )

    vocab_size, embedding_dim = embedding_matrix.shape
    if args.embedding_dim != embedding_dim:
        raise ValueError(
            f"--embedding-dim {args.embedding_dim} does not match matrix dimension {embedding_dim}"
        )
    kernels = tuple(int(value.strip()) for value in args.kernels.split(",") if value.strip())
    model_config = TextCNNConfig(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        kernel_sizes=kernels,
        num_filters=args.filters,
        dropout=args.dropout,
        freeze_embeddings=args.freeze_embeddings,
    )
    train_config = TextCNNTrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        freeze_epochs=args.freeze_epochs,
    )

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    levels = [float(value.strip()) for value in args.levels.split(",") if value.strip()]

    print(
        f"TextCNN: device={device}, train_source={len(full_train_dataset)}, "
        f"dev={len(dev_dataset)}, vocab={vocab_size}, kernels={kernels}"
    )

    results = []
    experiments = (
        [(level, "lvl" + str(int(level * 100))) for level in levels]
        if args.mode == "scaling"
        else [(1.0, "full_train")]
    )

    for level, experiment_name in experiments:
        for seed in seeds:
            train_dataset = (
                full_train_dataset
                if experiment_name == "full_train"
                else scaled_train_dataset(full_train_dataset, level, seed)
            )
            print(f"\nTraining TextCNN: experiment={experiment_name}, seed={seed}, train={len(train_dataset)}")
            model, dev_metrics, state_dict, history = train_one_seed(
                train_dataset,
                dev_dataset,
                model_config,
                train_config,
                embedding_matrix=embedding_matrix,
                seed=seed,
                device=device,
                verbose=True,
            )
            threshold = float(
                find_optimal_threshold(
                    dev_dataset.labels.astype(int),
                    predict_probabilities(model, dev_dataset, device),
                )[0]
            )
            checkpoint = args.models_dir / f"textcnn_{experiment_name}_s{seed}.pt"
            save_checkpoint(
                checkpoint,
                state_dict=state_dict,
                model_config=model_config,
                hyperparams=train_config,
                seed=seed,
                best_epoch=len(history),
                optimal_threshold=threshold,
                dev_metrics=dev_metrics,
            )

            seen_metrics = evaluate_and_write_predictions(
                model,
                test_seen_dataset,
                device,
                threshold,
                args.preds_dir / f"textcnn_{experiment_name}_test_seen.csv",
            )
            unseen_metrics = evaluate_and_write_predictions(
                model,
                test_unseen_dataset,
                device,
                threshold,
                args.preds_dir / f"textcnn_{experiment_name}_test_unseen.csv",
            )
            results.append(
                {
                    "seed": seed,
                    "correction_level": level,
                    "train_records": len(train_dataset),
                    "checkpoint": str(checkpoint),
                    "dev_macro_f1": dev_metrics["macro_f1"],
                    "test_seen_macro_f1": seen_metrics.get("macro_f1"),
                    "test_unseen_macro_f1": unseen_metrics.get("macro_f1"),
                    "threshold": threshold,
                }
            )
            print(
                f"Seed {seed}: dev={dev_metrics['macro_f1']:.4f}, "
                f"seen={seen_metrics.get('macro_f1', 0):.4f}, "
                f"unseen={unseen_metrics.get('macro_f1', 0):.4f}"
            )

    summary = {
        "model": "TextCNN+PhoW2V",
        "model_config": model_config.to_dict(),
        "training_config": train_config.to_dict(),
        "seeds": seeds,
        "records": {
            "train_source": len(full_train_dataset),
            "dev_gold": len(dev_dataset),
            "test_seen": len(test_seen_dataset),
            "test_unseen": len(test_unseen_dataset),
        },
        "runs": results,
    }
    summary_path = args.reports_dir / "textcnn_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(results).to_csv(args.reports_dir / "textcnn_runs.csv", index=False)
    print(f"Saved TextCNN summary: {summary_path}")


if __name__ == "__main__":
    main()
