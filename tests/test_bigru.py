from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.modeling.bigru import BiGRUClassifier, BiGRUConfig
from ds_project.modeling.sequence import PAD_ID


def test_forward_output_shape():
    config = BiGRUConfig(vocab_size=20, embedding_dim=12, hidden_size=8)
    model = BiGRUClassifier(config)
    token_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]])
    lengths = torch.tensor([3, 2])

    output = model(token_ids, lengths)
    assert output.shape == (2,)
    assert torch.isfinite(output).all()


def test_embedding_is_random_trainable_and_padding_is_zero():
    torch.manual_seed(42)
    model = BiGRUClassifier(BiGRUConfig(vocab_size=10, embedding_dim=6, hidden_size=4))

    assert model.embedding.weight.requires_grad
    assert torch.equal(
        model.embedding.weight[PAD_ID].detach(), torch.zeros(6)
    )

    before = model.embedding.weight.detach().clone()
    token_ids = torch.tensor([[2, 3, 0], [4, 5, 0]])
    lengths = torch.tensor([2, 2])
    loss = model(token_ids, lengths).sum()
    loss.backward()

    assert model.embedding.weight.grad is not None
    assert torch.count_nonzero(model.embedding.weight.grad[2:]).item() > 0
    assert torch.equal(before[PAD_ID], torch.zeros(6))


def test_empty_sequence_is_handled():
    model = BiGRUClassifier(BiGRUConfig(vocab_size=10, embedding_dim=6, hidden_size=4))
    token_ids = torch.tensor([[0, 0, 0], [2, 3, 0]])
    lengths = torch.tensor([0, 2])
    output = model(token_ids, lengths)
    assert output.shape == (2,)
    assert torch.isfinite(output).all()
