from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

from ds_project.modeling.sequence import PAD_ID, SequenceDataset

PoolingMode = Literal["mean_max", "attention", "mean_max_attn", "last"]


@dataclass(frozen=True)
class BiLSTMConfig:
    vocab_size: int
    embedding_dim: int = 300
    hidden_size: int = 128
    num_layers: int = 1
    dropout: float = 0.5
    embedding_dropout: float = 0.3
    pooling: PoolingMode = "mean_max"
    freeze_embeddings: bool = False
    padding_idx: int = PAD_ID

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be at least 1")
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be at least 1")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.embedding_dropout < 1.0:
            raise ValueError("embedding_dropout must be in [0, 1)")
        if self.pooling not in ("mean_max", "attention", "mean_max_attn", "last"):
            raise ValueError(f"unsupported pooling mode: {self.pooling!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BiLSTMConfig:
        return cls(
            vocab_size=int(payload["vocab_size"]),
            embedding_dim=int(payload.get("embedding_dim", 300)),
            hidden_size=int(payload.get("hidden_size", 128)),
            num_layers=int(payload.get("num_layers", 1)),
            dropout=float(payload.get("dropout", 0.5)),
            embedding_dropout=float(payload.get("embedding_dropout", 0.3)),
            pooling=payload.get("pooling", "mean_max"),
            freeze_embeddings=bool(payload.get("freeze_embeddings", False)),
            padding_idx=int(payload.get("padding_idx", PAD_ID)),
        )


@dataclass(frozen=True)
class TrainHyperparams:
    batch_size: int = 64
    epochs: int = 20
    lr: float = 5e-4
    embedding_lr_scale: float = 0.1
    weight_decay: float = 1e-2
    embedding_weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 5
    lr_patience: int = 2
    freeze_epochs: int = 2
    label_smoothing: float = 0.05
    use_pos_weight: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in [0, 0.5)")
        if self.freeze_epochs < 0:
            raise ValueError("freeze_epochs must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainHyperparams:
        return cls(
            batch_size=int(payload.get("batch_size", 64)),
            epochs=int(payload.get("epochs", 20)),
            lr=float(payload.get("lr", 5e-4)),
            embedding_lr_scale=float(payload.get("embedding_lr_scale", 0.1)),
            weight_decay=float(payload.get("weight_decay", 1e-2)),
            embedding_weight_decay=float(payload.get("embedding_weight_decay", 1e-4)),
            grad_clip=float(payload.get("grad_clip", 1.0)),
            patience=int(payload.get("patience", 5)),
            lr_patience=int(payload.get("lr_patience", 2)),
            freeze_epochs=int(payload.get("freeze_epochs", 2)),
            label_smoothing=float(payload.get("label_smoothing", 0.05)),
            use_pos_weight=bool(payload.get("use_pos_weight", False)),
        )


@dataclass
class TrainResult:
    best_epoch: int
    best_dev_roc_auc: float
    best_dev_loss: float
    best_dev_macro_f1: float
    optimal_threshold: float
    best_dev_macro_f1_tuned: float
    best_dev_metrics: dict[str, Any]
    best_dev_probabilities: np.ndarray
    history: list[dict[str, Any]]
    best_state_dict: dict[str, torch.Tensor]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(preferred)


class TorchSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, dataset: SequenceDataset) -> None:
        self.token_ids = torch.as_tensor(dataset.token_ids, dtype=torch.long)
        self.lengths = torch.as_tensor(dataset.lengths, dtype=torch.long)
        self.labels = (
            torch.as_tensor(dataset.labels, dtype=torch.float32)
            if dataset.labels is not None
            else None
        )
        self.record_id = dataset.record_id

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {
            "token_ids": self.token_ids[index],
            "length": self.lengths[index],
        }
        if self.labels is not None:
            item["label"] = self.labels[index]
        return item


class SpatialDropout1D(nn.Module):
    def __init__(self, p: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout1d(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.dropout.p == 0.0:
            return x
        return self.dropout(x.transpose(1, 2)).transpose(1, 2)


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        config: BiLSTMConfig,
        embedding_matrix: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.padding_idx,
        )

        if embedding_matrix is not None:
            matrix = np.asarray(embedding_matrix, dtype=np.float32)
            expected_shape = (config.vocab_size, config.embedding_dim)
            if matrix.shape != expected_shape:
                raise ValueError(
                    f"embedding_matrix shape {matrix.shape} does not match {expected_shape}"
                )
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(matrix))
                self.embedding.weight[config.padding_idx].zero_()

        self.embedding.weight.requires_grad = not config.freeze_embeddings
        self.embed_dropout = SpatialDropout1D(config.embedding_dropout)

        self.lstm = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        lstm_out_dim = config.hidden_size * 2
        if config.pooling in ("attention", "mean_max_attn"):
            self.attention = nn.Sequential(
                nn.Linear(lstm_out_dim, config.hidden_size),
                nn.Tanh(),
                nn.Linear(config.hidden_size, 1),
            )
        else:
            self.attention = None

        if config.pooling == "mean_max_attn":
            pooled_dim = lstm_out_dim * 3
        elif config.pooling == "mean_max":
            pooled_dim = lstm_out_dim * 2
        else:
            pooled_dim = lstm_out_dim

        self.layer_norm = nn.LayerNorm(pooled_dim)
        self.head_dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(pooled_dim, 1)
        self._init_lstm_weights()

    def _init_lstm_weights(self) -> None:
        hidden = self.config.hidden_size
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # PyTorch LSTM gate order: (input, forget, cell, output).
                # Initialize forget-gate bias to 1.0 for stable gradient flow.
                with torch.no_grad():
                    param[hidden : 2 * hidden].fill_(1.0)

    def _mean_max_pool(
        self,
        outputs: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        non_empty: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(outputs.dtype)
        denom = lengths.clamp(min=1).unsqueeze(-1).to(outputs.dtype)
        mean_pool = (outputs * mask_f).sum(dim=1) / denom

        masked_for_max = outputs.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pool = masked_for_max.max(dim=1).values
        max_pool = torch.where(
            non_empty.unsqueeze(-1),
            max_pool,
            torch.zeros_like(max_pool),
        )
        return torch.cat([mean_pool, max_pool], dim=-1)

    def _attention_pool(
        self,
        outputs: torch.Tensor,
        mask: torch.Tensor,
        non_empty: torch.Tensor,
    ) -> torch.Tensor:
        assert self.attention is not None
        scores = self.attention(outputs).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(
            non_empty.unsqueeze(-1),
            weights,
            torch.zeros_like(weights),
        )
        return torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)

    def _pool(
        self,
        outputs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, feat_dim = outputs.shape
        device = outputs.device
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1)  # (B, T)
        non_empty = lengths > 0

        if self.config.pooling == "mean_max":
            return self._mean_max_pool(outputs, lengths, mask, non_empty)

        if self.config.pooling == "attention":
            return self._attention_pool(outputs, mask, non_empty)

        if self.config.pooling == "mean_max_attn":
            mm = self._mean_max_pool(outputs, lengths, mask, non_empty)
            attn = self._attention_pool(outputs, mask, non_empty)
            return torch.cat([mm, attn], dim=-1)

        half = feat_dim // 2
        last_idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(batch_size, device=device)
        fwd_last = outputs[batch_idx, last_idx, :half]
        bwd_first = outputs[:, 0, half:]
        pooled = torch.cat([fwd_last, bwd_first], dim=-1)
        return torch.where(non_empty.unsqueeze(-1), pooled, torch.zeros_like(pooled))

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.size(1)
        embedded = self.embed_dropout(self.embedding(token_ids))

        if token_ids.device.type == "mps":
            outputs, _ = self.lstm(embedded)
        else:
            safe_lengths = lengths.clamp(min=1, max=seq_len).to("cpu")
            packed = pack_padded_sequence(
                embedded,
                safe_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.lstm(packed)
            outputs, _ = pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=seq_len,
            )

        pooled = self._pool(outputs, lengths.clamp(min=0, max=seq_len))
        logits = self.classifier(self.head_dropout(self.layer_norm(pooled)))
        return logits.squeeze(-1)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])

    per_class_p = precision_score(
        y_true_arr, y_pred_arr, labels=[0, 1], average=None, zero_division=0
    )
    per_class_r = recall_score(
        y_true_arr, y_pred_arr, labels=[0, 1], average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true_arr, y_pred_arr, labels=[0, 1], average=None, zero_division=0
    )

    metrics: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_precision": float(
            precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "non_clickbait_precision": float(per_class_p[0]),
        "non_clickbait_recall": float(per_class_r[0]),
        "non_clickbait_f1": float(per_class_f1[0]),
        "clickbait_precision": float(per_class_p[1]),
        "clickbait_recall": float(per_class_r[1]),
        "clickbait_f1": float(per_class_f1[1]),
        "support_non_clickbait": int((y_true_arr == 0).sum()),
        "support_clickbait": int((y_true_arr == 1).sum()),
        "confusion_matrix": cm.tolist(),
    }

    if probabilities is not None and len(np.unique(y_true_arr)) == 2:
        probs = np.asarray(probabilities, dtype=np.float64)
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, probs))
        metrics["pr_auc"] = float(average_precision_score(y_true_arr, probs))

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    low: float = 0.20,
    high: float = 0.80,
    steps: int = 61,
) -> tuple[float, float]:
    y_true_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=np.float64)

    best_tau = 0.5
    best_f1 = -1.0
    for tau in np.linspace(low, high, steps):
        preds = (probs >= tau).astype(int)
        score = float(f1_score(y_true_arr, preds, average="macro", zero_division=0))
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and abs(tau - 0.5) < abs(best_tau - 0.5)
        ):
            best_f1 = score
            best_tau = float(round(tau, 4))
    return best_tau, best_f1


def find_shared_optimal_threshold(
    y_true: np.ndarray,
    probabilities_list: list[np.ndarray],
    *,
    low: float = 0.20,
    high: float = 0.80,
    steps: int = 61,
) -> tuple[float, float]:
    """Select one Dev threshold maximizing mean Macro-F1 across multiple seeds."""
    if not probabilities_list:
        raise ValueError("probabilities_list must be non-empty")
    y_true_arr = np.asarray(y_true, dtype=int)
    prob_arrays = [np.asarray(p, dtype=np.float64) for p in probabilities_list]

    best_tau = 0.5
    best_mean_f1 = -1.0
    for tau in np.linspace(low, high, steps):
        scores = [
            float(f1_score(y_true_arr, (p >= tau).astype(int), average="macro", zero_division=0))
            for p in prob_arrays
        ]
        mean_score = float(np.mean(scores))
        if mean_score > best_mean_f1 + 1e-12 or (
            abs(mean_score - best_mean_f1) <= 1e-12 and abs(tau - 0.5) < abs(best_tau - 0.5)
        ):
            best_mean_f1 = mean_score
            best_tau = float(round(tau, 4))
    return best_tau, best_mean_f1


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    dataset: SequenceDataset,
    *,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    torch_device = resolve_device(str(device)) if isinstance(device, str) else device
    model.eval()
    loader = DataLoader(TorchSequenceDataset(dataset), batch_size=batch_size, shuffle=False)
    chunks: list[np.ndarray] = []
    for batch in loader:
        token_ids = batch["token_ids"].to(torch_device)
        lengths = batch["length"].to(torch_device)
        logits = model(token_ids, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()
        chunks.append(probs)
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _build_optimizer(
    model: BiLSTMClassifier,
    hyperparams: TrainHyperparams,
    *,
    include_embeddings: bool,
) -> torch.optim.Optimizer:
    embed_params: list[nn.Parameter] = []
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if name.startswith("embedding."):
            if include_embeddings and param.requires_grad:
                embed_params.append(param)
        elif param.requires_grad:
            if param.ndim < 2 or "bias" in name or "layer_norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append(
            {
                "params": decay_params,
                "lr": hyperparams.lr,
                "weight_decay": hyperparams.weight_decay,
            }
        )
    if no_decay_params:
        param_groups.append(
            {
                "params": no_decay_params,
                "lr": hyperparams.lr,
                "weight_decay": 0.0,
            }
        )
    if embed_params:
        param_groups.append(
            {
                "params": embed_params,
                "lr": hyperparams.lr * hyperparams.embedding_lr_scale,
                "weight_decay": hyperparams.embedding_weight_decay,
            }
        )
    return torch.optim.AdamW(param_groups)


def _safe_roc_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float(f1_score(y_true, (probs >= 0.5).astype(int), average="macro", zero_division=0))
    return float(roc_auc_score(y_true, probs))


def _safe_pr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(average_precision_score(y_true, probs))


def train_bilstm_run(
    train_dataset: SequenceDataset,
    dev_dataset: SequenceDataset,
    model_config: BiLSTMConfig,
    hyperparams: TrainHyperparams,
    *,
    embedding_matrix: np.ndarray | None = None,
    seed: int = 2026,
    device: str | torch.device = "auto",
    fixed_threshold: float | None = None,
    verbose: bool = True,
) -> TrainResult:
    if train_dataset.labels is None or dev_dataset.labels is None:
        raise ValueError("train_dataset and dev_dataset must include labels")

    set_seed(seed)
    torch_device = resolve_device(str(device)) if isinstance(device, str) else device

    model = BiLSTMClassifier(model_config, embedding_matrix=embedding_matrix).to(torch_device)

    gradual_unfreeze = (
        not model_config.freeze_embeddings and hyperparams.freeze_epochs > 0
    )
    if gradual_unfreeze:
        model.embedding.weight.requires_grad = False

    pos_weight_tensor: torch.Tensor | None = None
    if hyperparams.use_pos_weight:
        positives = float((train_dataset.labels == 1).sum())
        negatives = float((train_dataset.labels == 0).sum())
        if positives > 0:
            pos_weight_tensor = torch.tensor([negatives / positives], device=torch_device)

    train_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    dev_criterion = nn.BCEWithLogitsLoss()

    optimizer = _build_optimizer(
        model,
        hyperparams,
        include_embeddings=(not model_config.freeze_embeddings and not gradual_unfreeze),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=hyperparams.lr_patience
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TorchSequenceDataset(train_dataset),
        batch_size=hyperparams.batch_size,
        shuffle=True,
        generator=generator,
    )
    dev_loader = DataLoader(
        TorchSequenceDataset(dev_dataset),
        batch_size=max(hyperparams.batch_size * 2, 128),
        shuffle=False,
    )

    y_dev = dev_dataset.labels.astype(int)
    best_epoch = 0
    best_dev_auc = -1.0
    best_dev_loss = float("inf")
    best_dev_f1_05 = -1.0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    embeddings_unfrozen = not gradual_unfreeze

    for epoch in range(1, hyperparams.epochs + 1):
        # Stage 2: Unfreeze pretrained embeddings after warmup epochs
        if gradual_unfreeze and not embeddings_unfrozen and epoch == hyperparams.freeze_epochs + 1:
            model.embedding.weight.requires_grad = True
            current_head_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.add_param_group(
                {
                    "params": [model.embedding.weight],
                    "lr": current_head_lr * hyperparams.embedding_lr_scale,
                    "weight_decay": hyperparams.embedding_weight_decay,
                }
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=hyperparams.lr_patience
            )
            embeddings_unfrozen = True
            epochs_without_improvement = 0
            if verbose:
                print(
                    f"  [Epoch {epoch:02d}] Unfroze PhoW2V embeddings "
                    f"(embed_lr={current_head_lr * hyperparams.embedding_lr_scale:.2e})"
                )

        model.train()
        running_loss = 0.0
        total_examples = 0

        for batch in train_loader:
            token_ids = batch["token_ids"].to(torch_device)
            lengths = batch["length"].to(torch_device)
            labels = batch["label"].to(torch_device)

            if hyperparams.label_smoothing > 0.0:
                eps = hyperparams.label_smoothing
                targets = labels * (1.0 - eps) + 0.5 * eps
            else:
                targets = labels

            optimizer.zero_grad(set_to_none=True)
            logits = model(token_ids, lengths)
            loss = train_criterion(logits, targets)
            loss.backward()
            if hyperparams.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), hyperparams.grad_clip)
            optimizer.step()

            # Ensure padding_idx row remains exact zero even under AdamW weight decay
            if model.embedding.weight.requires_grad:
                with torch.no_grad():
                    model.embedding.weight[model_config.padding_idx].zero_()

            batch_len = token_ids.size(0)
            running_loss += float(loss.item()) * batch_len
            total_examples += batch_len

        train_loss = running_loss / max(total_examples, 1)

        model.eval()
        dev_loss_sum = 0.0
        dev_count = 0
        dev_prob_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for batch in dev_loader:
                token_ids = batch["token_ids"].to(torch_device)
                lengths = batch["length"].to(torch_device)
                labels = batch["label"].to(torch_device)
                logits = model(token_ids, lengths)
                loss = dev_criterion(logits, labels)
                dev_loss_sum += float(loss.item()) * token_ids.size(0)
                dev_count += token_ids.size(0)
                dev_prob_chunks.append(torch.sigmoid(logits).cpu().numpy())

        dev_loss = dev_loss_sum / max(dev_count, 1)
        dev_probs = np.concatenate(dev_prob_chunks, axis=0)
        dev_auc = _safe_roc_auc(y_dev, dev_probs)
        dev_pr_auc = _safe_pr_auc(y_dev, dev_probs)
        dev_f1_05 = float(f1_score(y_dev, (dev_probs >= 0.5).astype(int), average="macro", zero_division=0))
        dev_tau, dev_f1_tuned = find_optimal_threshold(y_dev, dev_probs)

        current_lr = float(optimizer.param_groups[0]["lr"])
        if embeddings_unfrozen or model_config.freeze_embeddings:
            scheduler.step(dev_auc)

        history.append(
            {
                "epoch": epoch,
                "embeddings_trainable": bool(model.embedding.weight.requires_grad),
                "train_loss": round(train_loss, 6),
                "dev_loss": round(dev_loss, 6),
                "dev_roc_auc": round(dev_auc, 6),
                "dev_pr_auc": round(dev_pr_auc, 6),
                "dev_macro_f1_at_05": round(dev_f1_05, 6),
                "dev_macro_f1_tuned": round(dev_f1_tuned, 6),
                "dev_optimal_threshold": dev_tau,
                "lr": current_lr,
            }
        )

        if verbose:
            print(
                f"  Epoch {epoch:02d}/{hyperparams.epochs:02d} | "
                f"train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f} | "
                f"dev_auc={dev_auc:.4f} | dev_f1@0.5={dev_f1_05:.4f} | "
                f"dev_f1@tau({dev_tau:.2f})={dev_f1_tuned:.4f}"
            )

        # Threshold-free early stopping on Dev ROC-AUC (tie-break by lower dev_loss)
        if dev_auc > best_dev_auc + 1e-5 or (
            abs(dev_auc - best_dev_auc) <= 1e-5 and dev_loss < best_dev_loss
        ):
            best_dev_auc = dev_auc
            best_dev_loss = dev_loss
            best_dev_f1_05 = dev_f1_05
            best_epoch = epoch
            best_state_dict = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if (
                (embeddings_unfrozen or model_config.freeze_embeddings)
                and epochs_without_improvement >= hyperparams.patience
            ):
                if verbose:
                    print(
                        f"  Early stopping at epoch {epoch} "
                        f"(best epoch: {best_epoch}, best dev_auc: {best_dev_auc:.4f})"
                    )
                break

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    best_dev_probs = predict_probabilities(model, dev_dataset, device=torch_device)

    if fixed_threshold is not None:
        optimal_tau = float(fixed_threshold)
        best_dev_preds = (best_dev_probs >= optimal_tau).astype(int)
        best_dev_f1_tuned = float(
            f1_score(y_dev, best_dev_preds, average="macro", zero_division=0)
        )
    else:
        optimal_tau, best_dev_f1_tuned = find_optimal_threshold(y_dev, best_dev_probs)
        best_dev_preds = (best_dev_probs >= optimal_tau).astype(int)

    best_dev_metrics = compute_classification_metrics(
        y_dev, best_dev_preds, probabilities=best_dev_probs
    )

    return TrainResult(
        best_epoch=best_epoch,
        best_dev_roc_auc=best_dev_auc,
        best_dev_loss=best_dev_loss,
        best_dev_macro_f1=best_dev_f1_05,
        optimal_threshold=optimal_tau,
        best_dev_macro_f1_tuned=best_dev_f1_tuned,
        best_dev_metrics=best_dev_metrics,
        best_dev_probabilities=best_dev_probs,
        history=history,
        best_state_dict=best_state_dict,
    )


def save_checkpoint(
    path: str | Path,
    *,
    state_dict: dict[str, torch.Tensor],
    model_config: BiLSTMConfig,
    hyperparams: TrainHyperparams,
    seed: int,
    best_epoch: int,
    optimal_threshold: float,
    dev_metrics: dict[str, Any],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state_dict,
            "model_config": model_config.to_dict(),
            "hyperparams": hyperparams.to_dict(),
            "seed": seed,
            "best_epoch": best_epoch,
            "optimal_threshold": optimal_threshold,
            "dev_metrics": dev_metrics,
        },
        target,
    )


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[BiLSTMClassifier, dict[str, Any]]:
    torch_device = resolve_device(str(device)) if isinstance(device, str) else device
    payload = torch.load(Path(path), map_location=torch_device, weights_only=False)
    config = BiLSTMConfig.from_dict(payload["model_config"])
    model = BiLSTMClassifier(config).to(torch_device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
