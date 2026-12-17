from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.modeling.bilstm import (
    BiLSTMClassifier,
    BiLSTMConfig,
    TrainHyperparams,
    _build_optimizer,
    compute_classification_metrics,
    find_optimal_threshold,
    find_shared_optimal_threshold,
    load_checkpoint,
    predict_probabilities,
    save_checkpoint,
    set_seed,
    train_bilstm_run,
)
from ds_project.modeling.sequence import PAD_ID, SequenceDataset


class BiLSTMTests(unittest.TestCase):
    def test_forward_shapes_for_all_pooling_modes_and_multilayer(self) -> None:
        token_ids = torch.tensor([[2, 3, 4, 0], [5, 0, 0, 0]], dtype=torch.long)
        lengths = torch.tensor([3, 1], dtype=torch.long)

        for pooling in ("mean_max", "attention", "mean_max_attn", "last"):
            for num_layers in (1, 2):
                cfg = BiLSTMConfig(
                    vocab_size=10,
                    embedding_dim=8,
                    hidden_size=6,
                    num_layers=num_layers,
                    dropout=0.2,
                    embedding_dropout=0.2,
                    pooling=pooling,
                )
                model = BiLSTMClassifier(cfg)
                logits = model(token_ids, lengths)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())

    def test_zero_length_sequences_produce_finite_logits(self) -> None:
        token_ids = torch.tensor([[0, 0, 0], [2, 3, 0]], dtype=torch.long)
        lengths = torch.tensor([0, 2], dtype=torch.long)

        for pooling in ("mean_max", "attention", "mean_max_attn", "last"):
            cfg = BiLSTMConfig(vocab_size=8, embedding_dim=6, hidden_size=4, pooling=pooling)
            model = BiLSTMClassifier(cfg)
            model.eval()
            with torch.no_grad():
                logits = model(token_ids, lengths)
            self.assertEqual(logits.shape, (2,))
            self.assertTrue(torch.isfinite(logits).all())

    def test_pretrained_embeddings_zero_pad_and_respect_freeze(self) -> None:
        matrix = np.ones((6, 4), dtype=np.float32) * 0.5
        cfg = BiLSTMConfig(vocab_size=6, embedding_dim=4, hidden_size=4, freeze_embeddings=True)
        model = BiLSTMClassifier(cfg, embedding_matrix=matrix)

        self.assertFalse(model.embedding.weight.requires_grad)
        np.testing.assert_array_equal(model.embedding.weight[PAD_ID].detach().numpy(), np.zeros(4))
        np.testing.assert_allclose(model.embedding.weight[2].detach().numpy(), np.full(4, 0.5))

    def test_lstm_forget_bias_init_and_optimizer_no_decay_groups(self) -> None:
        cfg = BiLSTMConfig(vocab_size=10, embedding_dim=8, hidden_size=4, freeze_embeddings=False)
        model = BiLSTMClassifier(cfg)
        # Forget-gate slice [H : 2H] initialized to 1.0
        for name, param in model.lstm.named_parameters():
            if "bias" in name:
                np.testing.assert_allclose(param[4:8].detach().numpy(), np.ones(4))
                np.testing.assert_allclose(param[:4].detach().numpy(), np.zeros(4))
        hp = TrainHyperparams(lr=5e-4, weight_decay=1e-2, embedding_weight_decay=1e-4)
        opt = _build_optimizer(model, hp, include_embeddings=True)
        wds = [g["weight_decay"] for g in opt.param_groups]
        self.assertIn(1e-2, wds)
        self.assertIn(0.0, wds)
        self.assertIn(1e-4, wds)
        # Confirm LayerNorm and classifier.bias are in the 0.0 weight_decay group
        no_decay_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
        self.assertIn(id(model.layer_norm.weight), no_decay_ids)
        self.assertIn(id(model.layer_norm.bias), no_decay_ids)
        self.assertIn(id(model.classifier.bias), no_decay_ids)

    def test_metrics_and_threshold_selection(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        probs = np.array([0.1, 0.25, 0.35, 0.9])
        tau, best_f1 = find_optimal_threshold(y_true, probs)
        self.assertGreaterEqual(tau, 0.25)
        self.assertLessEqual(tau, 0.35)
        self.assertAlmostEqual(best_f1, 1.0)

        shared_tau, shared_f1 = find_shared_optimal_threshold(
            y_true, [probs, np.array([0.15, 0.28, 0.36, 0.85])]
        )
        self.assertGreaterEqual(shared_tau, 0.28)
        self.assertLessEqual(shared_tau, 0.35)
        self.assertAlmostEqual(shared_f1, 1.0)

        metrics = compute_classification_metrics(y_true, (probs >= tau).astype(int), probabilities=probs)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])

    def test_gradual_unfreeze_scheduler_pad_zero_and_fixed_threshold(self) -> None:
        rng = np.random.default_rng(7)
        n_train, n_dev, seq_len, vocab_size, emb_dim = 24, 12, 6, 12, 8

        train_ds = SequenceDataset(
            record_id=np.array([f"tr_{i}" for i in range(n_train)]),
            token_ids=rng.integers(2, vocab_size, size=(n_train, seq_len)),
            lengths=np.full(n_train, seq_len, dtype=np.int64),
            labels=np.array([i % 2 for i in range(n_train)], dtype=np.int64),
        )
        dev_ds = SequenceDataset(
            record_id=np.array([f"dv_{i}" for i in range(n_dev)]),
            token_ids=rng.integers(2, vocab_size, size=(n_dev, seq_len)),
            lengths=np.full(n_dev, seq_len, dtype=np.int64),
            labels=np.array([i % 2 for i in range(n_dev)], dtype=np.int64),
        )
        emb = rng.normal(0, 0.1, size=(vocab_size, emb_dim)).astype(np.float32)
        emb[PAD_ID] = 0.0

        cfg = BiLSTMConfig(
            vocab_size=vocab_size,
            embedding_dim=emb_dim,
            hidden_size=8,
            dropout=0.1,
            embedding_dropout=0.1,
            pooling="mean_max_attn",
            freeze_embeddings=False,
        )
        hp = TrainHyperparams(
            batch_size=8,
            epochs=5,
            lr=1e-2,
            freeze_epochs=1,
            lr_patience=1,
            patience=5,
            label_smoothing=0.05,
        )

        res = train_bilstm_run(
            train_ds,
            dev_ds,
            cfg,
            hp,
            embedding_matrix=emb,
            seed=42,
            device="cpu",
            fixed_threshold=0.42,
            verbose=False,
        )
        self.assertFalse(res.history[0]["embeddings_trainable"])
        self.assertTrue(res.history[1]["embeddings_trainable"])
        self.assertAlmostEqual(res.optimal_threshold, 0.42)
        np.testing.assert_array_equal(
            res.best_state_dict["embedding.weight"][PAD_ID].numpy(),
            np.zeros(emb_dim, dtype=np.float32),
        )

    def test_training_determinism_and_checkpoint_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        n_train, n_dev, seq_len, vocab_size, emb_dim = 24, 10, 6, 12, 8

        train_ds = SequenceDataset(
            record_id=np.array([f"tr_{i}" for i in range(n_train)]),
            token_ids=rng.integers(2, vocab_size, size=(n_train, seq_len)),
            lengths=np.full(n_train, seq_len, dtype=np.int64),
            labels=np.array([i % 2 for i in range(n_train)], dtype=np.int64),
        )
        dev_ds = SequenceDataset(
            record_id=np.array([f"dv_{i}" for i in range(n_dev)]),
            token_ids=rng.integers(2, vocab_size, size=(n_dev, seq_len)),
            lengths=np.full(n_dev, seq_len, dtype=np.int64),
            labels=np.array([i % 2 for i in range(n_dev)], dtype=np.int64),
        )
        emb = rng.normal(0, 0.1, size=(vocab_size, emb_dim)).astype(np.float32)
        emb[PAD_ID] = 0.0

        cfg = BiLSTMConfig(vocab_size=vocab_size, embedding_dim=emb_dim, hidden_size=8, dropout=0.1)
        hp = TrainHyperparams(batch_size=8, epochs=3, lr=1e-2, freeze_epochs=1, patience=3)

        res1 = train_bilstm_run(
            train_ds, dev_ds, cfg, hp, embedding_matrix=emb, seed=42, device="cpu", verbose=False
        )
        res2 = train_bilstm_run(
            train_ds, dev_ds, cfg, hp, embedding_matrix=emb, seed=42, device="cpu", verbose=False
        )
        self.assertEqual(res1.best_epoch, res2.best_epoch)
        self.assertAlmostEqual(res1.best_dev_roc_auc, res2.best_dev_roc_auc, places=6)

        set_seed(42)
        model = BiLSTMClassifier(cfg)
        model.load_state_dict(res1.best_state_dict)
        probs_before = predict_probabilities(model, dev_ds, device="cpu")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "bilstm.pt"
            save_checkpoint(
                ckpt,
                state_dict=res1.best_state_dict,
                model_config=cfg,
                hyperparams=hp,
                seed=42,
                best_epoch=res1.best_epoch,
                optimal_threshold=res1.optimal_threshold,
                dev_metrics=res1.best_dev_metrics,
            )
            loaded_model, payload = load_checkpoint(ckpt, device="cpu")

        probs_after = predict_probabilities(loaded_model, dev_ds, device="cpu")
        np.testing.assert_allclose(probs_before, probs_after, rtol=1e-6, atol=1e-6)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["optimal_threshold"], res1.optimal_threshold)


if __name__ == "__main__":
    unittest.main()
