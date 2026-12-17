from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ds_project.modeling.sequence import PAD_ID


@dataclass(frozen=True)
class BiGRUConfig:
    vocab_size: int
    embedding_dim: int = 300
    hidden_size: int = 128
    dropout: float = 0.5
    padding_idx: int = PAD_ID

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.embedding_dim < 1 or self.hidden_size < 1:
            raise ValueError("embedding_dim and hidden_size must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BiGRUClassifier(nn.Module):
    """BiGRU text classifier with randomly initialized, trainable embeddings."""

    def __init__(self, config: BiGRUConfig) -> None:
        super().__init__()
        self.config = config

        # No PhoW2V matrix is loaded here. Every word vector starts randomly.
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.padding_idx,
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.embedding.weight[config.padding_idx].zero_()
        self.embedding.weight.requires_grad = True

        self.embedding_dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        output_size = config.hidden_size * 2
        self.layer_norm = nn.LayerNorm(output_size * 2)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(output_size * 2, 1)
        self._initialize_gru()

    def _initialize_gru(self) -> None:
        for name, parameter in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                nn.init.orthogonal_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence_length)")
        if token_ids.size(1) == 0:
            raise ValueError("sequence_length must be greater than zero")

        sequence_length = token_ids.size(1)
        embedded = self.embedding_dropout(self.embedding(token_ids))

        # Empty sequences are temporarily treated as length 1 for packing.
        safe_lengths = lengths.clamp(min=1, max=sequence_length).to("cpu")
        packed = pack_padded_sequence(
            embedded,
            safe_lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        outputs, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=sequence_length,
        )

        mask = (
            torch.arange(sequence_length, device=token_ids.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        mask_float = mask.unsqueeze(-1).to(outputs.dtype)
        denominator = lengths.clamp(min=1).unsqueeze(-1).to(outputs.dtype)

        mean_pool = (outputs * mask_float).sum(dim=1) / denominator
        max_pool = outputs.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        max_pool = torch.where(
            (lengths > 0).unsqueeze(-1), max_pool, torch.zeros_like(max_pool)
        )

        pooled = torch.cat([mean_pool, max_pool], dim=1)
        pooled = self.layer_norm(pooled)
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        return logits
