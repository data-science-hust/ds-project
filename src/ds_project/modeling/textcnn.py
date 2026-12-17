from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ds_project.modeling.sequence import PAD_ID


@dataclass(frozen=True)
class TextCNNConfig:
    vocab_size: int
    embedding_dim: int = 300
    kernel_sizes: tuple[int, ...] = (2, 3, 4, 5)
    num_filters: int = 128
    dropout: float = 0.5
    padding_idx: int = PAD_ID
    freeze_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.embedding_dim < 1 or self.num_filters < 1:
            raise ValueError("embedding_dim and num_filters must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not self.kernel_sizes:
            raise ValueError("kernel_sizes must not be empty")
        if any(kernel_size < 1 for kernel_size in self.kernel_sizes):
            raise ValueError("kernel_sizes must contain positive integers")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kernel_sizes"] = list(self.kernel_sizes)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TextCNNConfig":
        values = dict(payload)
        values["kernel_sizes"] = tuple(values.get("kernel_sizes", (2, 3, 4, 5)))
        return cls(**values)


@dataclass(frozen=True)
class TextCNNTrainConfig:
    batch_size: int = 64
    epochs: int = 20
    learning_rate: float = 5e-4
    weight_decay: float = 1e-2
    embedding_weight_decay: float = 1e-4
    patience: int = 5
    lr_patience: int = 2
    label_smoothing: float = 0.05
    freeze_epochs: int = 0
    embedding_lr_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, epochs, and patience must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TextCNNTrainConfig":
        return cls(**payload)


class TextCNNClassifier(nn.Module):
    def __init__(
        self,
        config: TextCNNConfig,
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
            expected = (config.vocab_size, config.embedding_dim)
            if matrix.shape != expected:
                raise ValueError(
                    f"embedding_matrix shape {matrix.shape} does not match {expected}"
                )
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(matrix))
                self.embedding.weight[config.padding_idx].zero_()

        self.embedding.weight.requires_grad = not config.freeze_embeddings
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=config.embedding_dim,
                    out_channels=config.num_filters,
                    kernel_size=kernel_size,
                )
                for kernel_size in config.kernel_sizes
            ]
        )
        feature_dim = config.num_filters * len(config.kernel_sizes)
        self.layer_norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(feature_dim, 1)
        self._initialize()

    def _initialize(self) -> None:
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
            nn.init.zeros_(conv.bias)
        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence_length)")
        if token_ids.size(1) == 0:
            raise ValueError("sequence_length must be greater than zero")

        embedded = self.embedding_dropout(self.embedding(token_ids))
        sequence_mask = (
            torch.arange(token_ids.size(1), device=token_ids.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        embedded = embedded.masked_fill(~sequence_mask.unsqueeze(-1), 0.0)
        channels = embedded.transpose(1, 2)

        features = []
        for conv in self.convs:
            kernel_size = conv.kernel_size[0]
            if channels.size(2) < kernel_size:
                pooled = torch.zeros(
                    (channels.size(0), conv.out_channels),
                    dtype=channels.dtype,
                    device=channels.device,
                )
            else:
                activated = torch.relu(conv(channels))
                pooled = torch.max(activated, dim=2).values
            features.append(pooled)

        features_tensor = torch.cat(features, dim=1)
        features_tensor = self.layer_norm(features_tensor)
        features_tensor = self.dropout(features_tensor)
        return self.classifier(features_tensor).squeeze(-1)


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    if isinstance(name, torch.device):
        return name
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(
    path: str | Path,
    *,
    state_dict: dict[str, torch.Tensor],
    model_config: TextCNNConfig,
    hyperparams: TextCNNTrainConfig,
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
) -> tuple[TextCNNClassifier, dict[str, Any]]:
    torch_device = resolve_device(device)
    payload = torch.load(Path(path), map_location=torch_device, weights_only=False)
    config = TextCNNConfig.from_dict(payload["model_config"])
    model = TextCNNClassifier(config).to(torch_device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
