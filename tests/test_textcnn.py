from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.modeling.sequence import PAD_ID
from ds_project.modeling.textcnn import (
    TextCNNClassifier,
    TextCNNConfig,
    TextCNNTrainConfig,
    load_checkpoint,
    save_checkpoint,
)


class TextCNNTests(unittest.TestCase):
    def test_forward_shapes_and_multiple_kernel_sizes(self) -> None:
        token_ids = torch.tensor([[2, 3, 4, 0], [5, 0, 0, 0]])
        lengths = torch.tensor([3, 1])

        model = TextCNNClassifier(
            TextCNNConfig(
                vocab_size=10,
                embedding_dim=8,
                kernel_sizes=(1, 2, 3, 5),
                num_filters=6,
                dropout=0.2,
            )
        )
        logits = model(token_ids, lengths)
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_empty_and_short_sequences_are_finite(self) -> None:
        token_ids = torch.tensor([[0, 0, 0], [2, 3, 0]])
        lengths = torch.tensor([0, 2])
        model = TextCNNClassifier(
            TextCNNConfig(vocab_size=8, embedding_dim=6, kernel_sizes=(2, 3), num_filters=4)
        )
        model.eval()
        logits = model(token_ids, lengths)
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_pretrained_embeddings_padding_and_freeze(self) -> None:
        matrix = np.ones((6, 4), dtype=np.float32) * 0.25
        config = TextCNNConfig(
            vocab_size=6,
            embedding_dim=4,
            kernel_sizes=(2,),
            num_filters=3,
            freeze_embeddings=True,
        )
        model = TextCNNClassifier(config, embedding_matrix=matrix)

        self.assertFalse(model.embedding.weight.requires_grad)
        np.testing.assert_array_equal(
            model.embedding.weight[PAD_ID].detach().numpy(),
            np.zeros(4),
        )
        np.testing.assert_allclose(
            model.embedding.weight[2].detach().numpy(),
            np.full(4, 0.25),
        )

    def test_backward_and_padding_gradient(self) -> None:
        model = TextCNNClassifier(
            TextCNNConfig(
                vocab_size=10,
                embedding_dim=6,
                kernel_sizes=(2, 3),
                num_filters=4,
            )
        )
        token_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]])
        lengths = torch.tensor([3, 2])
        model(token_ids, lengths).sum().backward()

        self.assertIsNotNone(model.embedding.weight.grad)
        self.assertEqual(model.embedding.weight.grad[PAD_ID].count_nonzero().item(), 0)
        self.assertGreater(model.convs[0].weight.grad.count_nonzero().item(), 0)

    def test_checkpoint_roundtrip(self) -> None:
        config = TextCNNConfig(vocab_size=10, embedding_dim=6, kernel_sizes=(2, 3), num_filters=4)
        train_config = TextCNNTrainConfig(epochs=2)
        model = TextCNNClassifier(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "textcnn.pt"
            save_checkpoint(
                checkpoint,
                state_dict=model.state_dict(),
                model_config=config,
                hyperparams=train_config,
                seed=42,
                best_epoch=2,
                optimal_threshold=0.31,
                dev_metrics={"macro_f1": 0.8},
            )
            loaded, payload = load_checkpoint(checkpoint, device="cpu")

            self.assertIsInstance(loaded, TextCNNClassifier)
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["optimal_threshold"], 0.31)


if __name__ == "__main__":
    unittest.main()
