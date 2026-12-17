from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.modeling.phobert import (
    INFERENCE_CONFIG_NAME,
    PadCollator,
    PhoBERTConfig,
    PhoBERTTrainConfig,
    TitleDataset,
    binary_metrics,
    build_optimizer,
    choose_max_length,
    compute_class_weights,
    find_threshold,
    load_checkpoint,
    macro_f1_rows,
    paired_bootstrap,
    predict_probs,
    save_checkpoint,
    train_model,
    truncate_ids,
)

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
PAD_ID = 1


def tiny_model() -> torch.nn.Module:
    from transformers import RobertaConfig, RobertaForSequenceClassification

    config = RobertaConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=32, max_position_embeddings=40, type_vocab_size=1,
                           pad_token_id=PAD_ID, bos_token_id=0, eos_token_id=2, num_labels=2)
    return RobertaForSequenceClassification(config)


def toy_sequences(n: int, seed: int = 0) -> tuple[list[list[int]], np.ndarray]:
    rng = np.random.default_rng(seed)
    ids, labels = [], []
    for i in range(n):
        label = i % 2
        body = rng.integers(4, 20, size=rng.integers(2, 7)) + (20 if label else 0)
        ids.append([0, *body.tolist(), 2])
        labels.append(label)
    return ids, np.array(labels)


class PhoBERTPreprocessingTests(unittest.TestCase):
    def test_choose_max_length_rounds_up_and_caps(self) -> None:
        lengths = list(range(1, 101))
        self.assertEqual(choose_max_length(lengths, 99.0, cap=256), 104)
        self.assertEqual(choose_max_length(lengths, 99.0, cap=64), 64)

    def test_truncate_keeps_final_token(self) -> None:
        self.assertEqual(truncate_ids([0, 5, 6, 7, 8, 2], 4), [0, 5, 6, 2])
        self.assertEqual(truncate_ids([0, 5, 2], 4), [0, 5, 2])

    def test_collator_pads_and_masks(self) -> None:
        batch = [TitleDataset([[0, 5, 6, 2], [0, 7, 2]], [1, 0])[i] for i in range(2)]
        out = PadCollator(PAD_ID)(batch)
        self.assertEqual(out["input_ids"].tolist(), [[0, 5, 6, 2], [0, 7, 2, PAD_ID]])
        self.assertEqual(out["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(out["labels"].tolist(), [1, 0])

    def test_dataset_rejects_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            TitleDataset([[0, 2]], [0, 1])


class PhoBERTConfigTests(unittest.TestCase):
    def test_train_config_roundtrip_and_validation(self) -> None:
        config = PhoBERTTrainConfig(lr=3e-5, class_weight="balanced")
        self.assertEqual(PhoBERTTrainConfig.from_dict({**config.to_dict(), "unknown": 1}), config)
        self.assertEqual(config.threshold_grid, {"start": 0.25, "stop": 0.75, "step": 0.01})
        for bad in ({"lr": 0}, {"class_weight": "inverse"}, {"grad_accum": 0}, {"eval_interval_epochs": 1.5},
                    {"threshold_start": 0.8}):
            with self.assertRaises(ValueError):
                PhoBERTTrainConfig(**bad)

    def test_model_config_validation(self) -> None:
        self.assertEqual(PhoBERTConfig.from_dict(PhoBERTConfig().to_dict()), PhoBERTConfig())
        with self.assertRaises(ValueError):
            PhoBERTConfig(max_length_cap=512)
        with self.assertRaises(ValueError):
            PhoBERTConfig(num_labels=3)

    def test_balanced_class_weights(self) -> None:
        np.testing.assert_allclose(compute_class_weights([0, 0, 0, 1], "balanced"), [4 / 6, 2.0], rtol=1e-6)
        self.assertIsNone(compute_class_weights([0, 1], None))


class PhoBERTMetricTests(unittest.TestCase):
    def test_binary_metrics_counts(self) -> None:
        m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["macro_f1"], 0.5)
        self.assertAlmostEqual(m["roc_auc"], 0.75)

    def test_threshold_tie_goes_to_closest_to_half(self) -> None:
        self.assertEqual(find_threshold([0, 1], [0.3, 0.7]), 0.5)

    def test_macro_f1_rows_matches_sklearn(self) -> None:
        rng = np.random.default_rng(0)
        y, p = rng.integers(0, 2, (5, 50)), rng.integers(0, 2, (5, 50))
        expected = [f1_score(y[i], p[i], average="macro", labels=[0, 1], zero_division=0) for i in range(5)]
        np.testing.assert_allclose(macro_f1_rows(y, p), expected)

    def test_paired_bootstrap_identical_predictions(self) -> None:
        y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
        pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])
        r = paired_bootstrap(y, pred, pred, n_boot=200, seed=1)
        self.assertEqual(r["delta_macro_f1"], 0.0)
        self.assertEqual((r["ci_low"], r["ci_high"]), (0.0, 0.0))
        self.assertFalse(r["significant_95"])


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class PhoBERTModelTests(unittest.TestCase):
    def test_optimizer_excludes_bias_and_layernorm_from_decay(self) -> None:
        model = tiny_model()
        optimizer = build_optimizer(model, PhoBERTTrainConfig(weight_decay=0.01))
        decay, no_decay = optimizer.param_groups
        self.assertEqual(decay["weight_decay"], 0.01)
        self.assertEqual(no_decay["weight_decay"], 0.0)
        names = {id(p): n for n, p in model.named_parameters()}
        self.assertTrue(all("bias" in names[id(p)] or "LayerNorm" in names[id(p)] for p in no_decay["params"]))
        self.assertEqual(len(decay["params"]) + len(no_decay["params"]), len(list(model.parameters())))

    def test_train_model_returns_best_dev_model(self) -> None:
        train_ids, train_y = toy_sequences(32, seed=0)
        dev_ids, dev_y = toy_sequences(12, seed=1)
        config = PhoBERTTrainConfig(lr=1e-3, epochs=2, batch_size=8, eval_batch_size=8)
        model, info, history = train_model(tiny_model, train_ids, train_y, dev_ids, dev_y, config,
                                           seed=7, device=torch.device("cpu"), pad_id=PAD_ID, verbose=False)
        self.assertEqual(info["total_updates"], 8)
        self.assertEqual(len(history), 4)
        self.assertGreaterEqual(int(history["is_best"].sum()), 1)
        self.assertAlmostEqual(info["best_dev_macro_f1_050"], history["dev_macro_f1_050"].max())
        probs = predict_probs(model, dev_ids, device=torch.device("cpu"), pad_id=PAD_ID)
        self.assertEqual(probs.shape, (12,))
        self.assertTrue(((probs >= 0) & (probs <= 1)).all())

    def test_train_model_is_reproducible(self) -> None:
        train_ids, train_y = toy_sequences(16, seed=0)
        config = PhoBERTTrainConfig(lr=1e-3, epochs=1, batch_size=8, class_weight="balanced")
        runs = [train_model(tiny_model, train_ids, train_y, train_ids, train_y, config, seed=3,
                            device=torch.device("cpu"), pad_id=PAD_ID, verbose=False)[2] for _ in range(2)]
        np.testing.assert_allclose(runs[0]["train_loss"], runs[1]["train_loss"])

    def test_checkpoint_roundtrip(self) -> None:
        model = tiny_model().eval()
        ids, _ = toy_sequences(4)
        before = predict_probs(model, ids, device=torch.device("cpu"), pad_id=PAD_ID)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = save_checkpoint(Path(tmpdir) / "run", model, dtype=torch.float32,
                                  inference_config={"threshold": 0.42, "max_length": 32, "seed": 2026})
            self.assertTrue((out / INFERENCE_CONFIG_NAME).exists())
            loaded, tokenizer, cfg = load_checkpoint(out, device="cpu")
            self.assertIsNone(tokenizer)
            self.assertEqual(cfg["threshold"], 0.42)
            after = predict_probs(loaded, ids, device=torch.device("cpu"), pad_id=PAD_ID)
        np.testing.assert_allclose(before, after, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
