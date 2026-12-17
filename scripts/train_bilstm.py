"""Train, tune (Dev-only), and evaluate BiLSTM + PhoW2V on the full corrected train set.

Usage:
    python scripts/train_bilstm.py --mode all
    python scripts/train_bilstm.py --mode tune
    python scripts/train_bilstm.py --mode train --config reports/dl/bilstm_best_config.json
    python scripts/train_bilstm.py --mode scaling --config reports/dl/bilstm_best_config.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.correction.loader import load_dev, load_subset, load_test, load_train_set
from ds_project.modeling.bilstm import (
    BiLSTMClassifier,
    BiLSTMConfig,
    TrainHyperparams,
    compute_classification_metrics,
    find_optimal_threshold,
    find_shared_optimal_threshold,
    load_checkpoint,
    predict_probabilities,
    resolve_device,
    save_checkpoint,
    train_bilstm_run,
)
from ds_project.modeling.sequence import SequenceDataset, load_sequence_split


def default_tuning_candidates() -> list[dict[str, Any]]:
    """Curated anti-overfitting candidates for multi-seed Dev-only selection."""
    return [
        {
            "name": "h128_l1_meanmax_unfreeze2_ls05",
            "model": {
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": False,
            },
            "train": {
                "batch_size": 64,
                "epochs": 20,
                "lr": 5e-4,
                "embedding_lr_scale": 0.1,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 1e-4,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 2,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h128_l1_meanmax_unfreeze2_ls10",
            "model": {
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": False,
            },
            "train": {
                "batch_size": 64,
                "epochs": 20,
                "lr": 5e-4,
                "embedding_lr_scale": 0.1,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 1e-4,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 2,
                "label_smoothing": 0.10,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h256_l1_meanmax_unfreeze2_ls05",
            "model": {
                "hidden_size": 256,
                "num_layers": 1,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": False,
            },
            "train": {
                "batch_size": 64,
                "epochs": 20,
                "lr": 5e-4,
                "embedding_lr_scale": 0.1,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 1e-4,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 2,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h128_l2_meanmax_unfreeze2_ls05",
            "model": {
                "hidden_size": 128,
                "num_layers": 2,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": False,
            },
            "train": {
                "batch_size": 64,
                "epochs": 20,
                "lr": 5e-4,
                "embedding_lr_scale": 0.1,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 1e-4,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 2,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h128_l1_meanmaxattn_unfreeze2_ls05",
            "model": {
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max_attn",
                "freeze_embeddings": False,
            },
            "train": {
                "batch_size": 64,
                "epochs": 20,
                "lr": 5e-4,
                "embedding_lr_scale": 0.1,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 1e-4,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 2,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h128_l1_meanmax_frozen_ls05",
            "model": {
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.4,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": True,
            },
            "train": {
                "batch_size": 64,
                "epochs": 25,
                "lr": 1e-3,
                "embedding_lr_scale": 0.0,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 0.0,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 0,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h256_l2_meanmax_frozen_ls05",
            "model": {
                "hidden_size": 256,
                "num_layers": 2,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": True,
            },
            "train": {
                "batch_size": 64,
                "epochs": 25,
                "lr": 1e-3,
                "embedding_lr_scale": 0.0,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 0.0,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 0,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
            },
        },
        {
            "name": "h128_l1_meanmax_unfreeze2_posw",
            "model": {
                "hidden_size": 128,
                "num_layers": 1,
                "dropout": 0.5,
                "embedding_dropout": 0.3,
                "pooling": "mean_max",
                "freeze_embeddings": False,
            },
            "train": {
                "batch_size": 64,
                "epochs": 20,
                "lr": 5e-4,
                "embedding_lr_scale": 0.1,
                "weight_decay": 1e-2,
                "embedding_weight_decay": 1e-4,
                "grad_clip": 1.0,
                "patience": 5,
                "lr_patience": 2,
                "freeze_epochs": 2,
                "label_smoothing": 0.05,
                "use_pos_weight": True,
            },
        },
    ]


def _align_gold_mask(
    dataset: SequenceDataset,
    gold_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    gold_map = (
        gold_df.dropna(subset=["record_id", "label"])
        .set_index("record_id")["label"]
        .astype(int)
        .to_dict()
    )
    indices = np.array(
        [idx for idx, rid in enumerate(dataset.record_id) if str(rid) in gold_map],
        dtype=int,
    )
    labels = np.array(
        [gold_map[str(dataset.record_id[idx])] for idx in indices],
        dtype=int,
    )
    return indices, labels


def _export_predictions(
    path: Path,
    record_ids: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "record_id": record_ids.astype(str),
            "predicted_label": preds.astype(int),
            "confidence_score": probs.astype(float),
        }
    ).to_csv(path, index=False)


def _aggregate_seed_metrics(per_seed: list[dict[str, Any]], split_key: str) -> dict[str, Any]:
    metric_keys = (
        "macro_f1",
        "accuracy",
        "roc_auc",
        "pr_auc",
        "macro_precision",
        "macro_recall",
        "clickbait_precision",
        "clickbait_recall",
        "clickbait_f1",
        "non_clickbait_precision",
        "non_clickbait_recall",
        "non_clickbait_f1",
    )
    summary: dict[str, Any] = {}
    for key in metric_keys:
        vals = [float(item[split_key][key]) for item in per_seed if key in item[split_key]]
        if not vals:
            continue
        summary[f"{key}_mean"] = round(float(np.mean(vals)), 6)
        ddof = 1 if len(vals) > 1 else 0
        summary[f"{key}_std"] = round(float(np.std(vals, ddof=ddof)), 6)
    return summary


def run_tuning(
    train_ds: SequenceDataset,
    dev_ds: SequenceDataset,
    embedding_matrix: np.ndarray,
    *,
    tuning_seeds: list[int],
    device: str,
    reports_dir: Path,
) -> dict[str, Any]:
    assert dev_ds.labels is not None
    y_dev = dev_ds.labels.astype(int)
    vocab_size, embedding_dim = embedding_matrix.shape
    candidates = default_tuning_candidates()
    results_rows: list[dict[str, Any]] = []
    best_payload: dict[str, Any] | None = None
    best_key: tuple[float, float] = (-1.0, -1.0)

    print(
        f"\n=== Phase A: Multi-Seed Dev-only Hyperparameter Tuning "
        f"({len(candidates)} candidates x {len(tuning_seeds)} seeds={tuning_seeds}) ==="
    )
    for idx, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        model_cfg = BiLSTMConfig(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            **candidate["model"],
        )
        train_hp = TrainHyperparams(**candidate["train"])

        print(f"\n[{idx}/{len(candidates)}] Candidate: {name}")
        t0 = time.time()
        seed_probs: list[np.ndarray] = []
        seed_aucs: list[float] = []
        seed_losses: list[float] = []
        seed_epochs: list[int] = []
        seed_f1_05: list[float] = []

        for t_seed in tuning_seeds:
            print(f"  -- tuning seed {t_seed} --")
            res = train_bilstm_run(
                train_ds,
                dev_ds,
                model_cfg,
                train_hp,
                embedding_matrix=embedding_matrix,
                seed=t_seed,
                device=device,
                verbose=True,
            )
            seed_probs.append(res.best_dev_probabilities)
            seed_aucs.append(res.best_dev_roc_auc)
            seed_losses.append(res.best_dev_loss)
            seed_epochs.append(res.best_epoch)
            seed_f1_05.append(res.best_dev_macro_f1)

        elapsed = time.time() - t0
        if train_hp.use_pos_weight:
            shared_tau = 0.5
            seed_metrics = [
                compute_classification_metrics(y_dev, (p >= shared_tau).astype(int), probabilities=p)
                for p in seed_probs
            ]
            mean_f1_shared = float(np.mean([m["macro_f1"] for m in seed_metrics]))
        else:
            shared_tau, mean_f1_shared = find_shared_optimal_threshold(y_dev, seed_probs)
            seed_metrics = [
                compute_classification_metrics(y_dev, (p >= shared_tau).astype(int), probabilities=p)
                for p in seed_probs
            ]
        ddof = 1 if len(seed_metrics) > 1 else 0
        f1_vals = [m["macro_f1"] for m in seed_metrics]
        acc_vals = [m["accuracy"] for m in seed_metrics]
        cb_f1_vals = [m["clickbait_f1"] for m in seed_metrics]
        cb_p_vals = [m["clickbait_precision"] for m in seed_metrics]
        cb_r_vals = [m["clickbait_recall"] for m in seed_metrics]

        mean_auc = float(np.mean(seed_aucs))
        mean_loss = float(np.mean(seed_losses))

        row = {
            "candidate": name,
            "hidden_size": model_cfg.hidden_size,
            "num_layers": model_cfg.num_layers,
            "dropout": model_cfg.dropout,
            "embedding_dropout": model_cfg.embedding_dropout,
            "pooling": model_cfg.pooling,
            "freeze_embeddings": model_cfg.freeze_embeddings,
            "freeze_epochs": train_hp.freeze_epochs,
            "lr": train_hp.lr,
            "embedding_lr_scale": train_hp.embedding_lr_scale,
            "weight_decay": train_hp.weight_decay,
            "label_smoothing": train_hp.label_smoothing,
            "use_pos_weight": train_hp.use_pos_weight,
            "mean_best_epoch": round(float(np.mean(seed_epochs)), 2),
            "shared_optimal_threshold": shared_tau,
            "dev_roc_auc_mean": round(mean_auc, 6),
            "dev_roc_auc_std": round(float(np.std(seed_aucs, ddof=ddof)), 6),
            "dev_loss_mean": round(mean_loss, 6),
            "dev_macro_f1_at_05_mean": round(float(np.mean(seed_f1_05)), 6),
            "dev_macro_f1_mean": round(mean_f1_shared, 6),
            "dev_macro_f1_std": round(float(np.std(f1_vals, ddof=ddof)), 6),
            "dev_accuracy_mean": round(float(np.mean(acc_vals)), 6),
            "dev_clickbait_f1_mean": round(float(np.mean(cb_f1_vals)), 6),
            "dev_clickbait_precision_mean": round(float(np.mean(cb_p_vals)), 6),
            "dev_clickbait_recall_mean": round(float(np.mean(cb_r_vals)), 6),
            "elapsed_sec": round(elapsed, 2),
        }
        results_rows.append(row)
        print(
            f"  => {name}: Dev Macro-F1={mean_f1_shared:.4f} ± {row['dev_macro_f1_std']:.4f} "
            f"(tau={shared_tau:.2f}) | Dev AUC={mean_auc:.4f} | Dev Loss={mean_loss:.4f} ({elapsed:.1f}s)"
        )

        cand_key = (round(mean_f1_shared, 6), round(mean_auc, 6))
        if cand_key > best_key:
            best_key = cand_key
            best_payload = {
                "selected_candidate": name,
                "selection_metric": "dev_macro_f1_mean_then_roc_auc",
                "tuning_seeds": tuning_seeds,
                "best_dev_macro_f1_mean": round(mean_f1_shared, 6),
                "best_dev_macro_f1_std": round(float(np.std(f1_vals, ddof=ddof)), 6),
                "best_dev_roc_auc_mean": round(mean_auc, 6),
                "mean_best_epoch": round(float(np.mean(seed_epochs)), 2),
                "optimal_threshold": shared_tau,
                "model_config": model_cfg.to_dict(),
                "hyperparams": train_hp.to_dict(),
                "dev_metrics_per_tuning_seed": {
                    str(s): m for s, m in zip(tuning_seeds, seed_metrics)
                },
            }

    assert best_payload is not None
    reports_dir.mkdir(parents=True, exist_ok=True)
    tuning_csv = reports_dir / "bilstm_tuning_results.csv"
    pd.DataFrame(results_rows).sort_values(
        ["dev_macro_f1_mean", "dev_roc_auc_mean"], ascending=[False, False]
    ).to_csv(tuning_csv, index=False)
    best_json = reports_dir / "bilstm_best_config.json"
    best_json.write_text(
        json.dumps(best_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\nBest candidate on Dev: {best_payload['selected_candidate']} "
        f"(Dev Macro-F1={best_payload['best_dev_macro_f1_mean']:.4f}, "
        f"Dev AUC={best_payload['best_dev_roc_auc_mean']:.4f}, "
        f"frozen tau*={best_payload['optimal_threshold']:.2f})"
    )
    print(f"Saved tuning table to {tuning_csv}")
    print(f"Saved best config to {best_json}")
    return best_payload


def run_final_training(
    train_ds: SequenceDataset,
    dev_ds: SequenceDataset,
    test_seen_ds: SequenceDataset,
    test_unseen_ds: SequenceDataset,
    seen_eval_indices: np.ndarray,
    seen_eval_y: np.ndarray,
    unseen_eval_indices: np.ndarray,
    unseen_eval_y: np.ndarray,
    embedding_matrix: np.ndarray,
    model_cfg: BiLSTMConfig,
    train_hp: TrainHyperparams,
    *,
    seeds: list[int],
    fixed_threshold: float | None,
    device: str,
    models_dir: Path,
    preds_dir: Path,
    reports_dir: Path,
    config_name: str,
    train_variant: str,
) -> dict[str, Any]:
    torch_device = resolve_device(device)
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Phase B: Final Training ({config_name}, seeds={seeds}, "
        f"fixed_tau={fixed_threshold}, device={torch_device}) ==="
    )

    per_seed_details: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []

    for seed_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {seed} ({seed_idx + 1}/{len(seeds)}) ---")
        t0 = time.time()
        res = train_bilstm_run(
            train_ds,
            dev_ds,
            model_cfg,
            train_hp,
            embedding_matrix=embedding_matrix,
            seed=seed,
            device=torch_device,
            fixed_threshold=fixed_threshold,
            verbose=True,
        )
        elapsed = time.time() - t0

        for entry in res.history:
            log_rows.append({"seed": seed, **entry})

        ckpt_path = models_dir / f"bilstm_full_train_s{seed}.pt"
        save_checkpoint(
            ckpt_path,
            state_dict=res.best_state_dict,
            model_config=model_cfg,
            hyperparams=train_hp,
            seed=seed,
            best_epoch=res.best_epoch,
            optimal_threshold=res.optimal_threshold,
            dev_metrics=res.best_dev_metrics,
        )

        model = BiLSTMClassifier(model_cfg).to(torch_device)
        model.load_state_dict(res.best_state_dict)
        model.eval()

        tau = res.optimal_threshold
        seen_probs = predict_probabilities(model, test_seen_ds, device=torch_device)
        seen_preds = (seen_probs >= tau).astype(int)
        unseen_probs = predict_probabilities(model, test_unseen_ds, device=torch_device)
        unseen_preds = (unseen_probs >= tau).astype(int)

        seen_metrics = compute_classification_metrics(
            seen_eval_y, seen_preds[seen_eval_indices], probabilities=seen_probs[seen_eval_indices]
        )
        unseen_metrics = compute_classification_metrics(
            unseen_eval_y,
            unseen_preds[unseen_eval_indices],
            probabilities=unseen_probs[unseen_eval_indices],
        )

        seen_pred_path = preds_dir / f"bilstm_full_train_s{seed}_test_seen.csv"
        unseen_pred_path = preds_dir / f"bilstm_full_train_s{seed}_test_unseen.csv"
        _export_predictions(seen_pred_path, test_seen_ds.record_id, seen_preds, seen_probs)
        _export_predictions(unseen_pred_path, test_unseen_ds.record_id, unseen_preds, unseen_probs)

        if seed_idx == 0:
            _export_predictions(
                preds_dir / "bilstm_full_train_test_seen.csv",
                test_seen_ds.record_id,
                seen_preds,
                seen_probs,
            )
            _export_predictions(
                preds_dir / "bilstm_full_train_test_unseen.csv",
                test_unseen_ds.record_id,
                unseen_preds,
                unseen_probs,
            )

        print(
            f"  Seed {seed} DONE ({elapsed:.1f}s) | best_epoch={res.best_epoch} | tau={tau:.2f} | "
            f"Dev F1={res.best_dev_metrics['macro_f1']:.4f} (AUC={res.best_dev_roc_auc:.4f}) | "
            f"Seen F1={seen_metrics['macro_f1']:.4f} | "
            f"Unseen F1={unseen_metrics['macro_f1']:.4f}"
        )

        rel_ckpt = (
            str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path)
        )
        rel_seen = (
            str(seen_pred_path.relative_to(ROOT))
            if seen_pred_path.is_relative_to(ROOT)
            else str(seen_pred_path)
        )
        rel_unseen = (
            str(unseen_pred_path.relative_to(ROOT))
            if unseen_pred_path.is_relative_to(ROOT)
            else str(unseen_pred_path)
        )

        per_seed_details.append(
            {
                "seed": seed,
                "best_epoch": res.best_epoch,
                "optimal_threshold": tau,
                "train_time_sec": round(elapsed, 2),
                "checkpoint_path": rel_ckpt,
                "test_seen_preds": rel_seen,
                "test_unseen_preds": rel_unseen,
                "dev": res.best_dev_metrics,
                "test_seen": seen_metrics,
                "test_unseen": unseen_metrics,
            }
        )

        run_rows.append(
            {
                "model": "BiLSTM+PhoW2V",
                "config_name": config_name,
                "train_variant": train_variant,
                "seed": seed,
                "best_epoch": res.best_epoch,
                "optimal_threshold": tau,
                "train_time_sec": round(elapsed, 2),
                "dev_macro_f1": round(res.best_dev_metrics["macro_f1"], 6),
                "dev_roc_auc": round(res.best_dev_metrics.get("roc_auc", 0.0), 6),
                "dev_accuracy": round(res.best_dev_metrics["accuracy"], 6),
                "dev_clickbait_precision": round(res.best_dev_metrics["clickbait_precision"], 6),
                "dev_clickbait_recall": round(res.best_dev_metrics["clickbait_recall"], 6),
                "dev_clickbait_f1": round(res.best_dev_metrics["clickbait_f1"], 6),
                "dev_non_clickbait_f1": round(res.best_dev_metrics["non_clickbait_f1"], 6),
                "test_seen_macro_f1": round(seen_metrics["macro_f1"], 6),
                "test_seen_roc_auc": round(seen_metrics.get("roc_auc", 0.0), 6),
                "test_seen_accuracy": round(seen_metrics["accuracy"], 6),
                "test_seen_clickbait_precision": round(seen_metrics["clickbait_precision"], 6),
                "test_seen_clickbait_recall": round(seen_metrics["clickbait_recall"], 6),
                "test_seen_clickbait_f1": round(seen_metrics["clickbait_f1"], 6),
                "test_seen_non_clickbait_f1": round(seen_metrics["non_clickbait_f1"], 6),
                "test_unseen_macro_f1": round(unseen_metrics["macro_f1"], 6),
                "test_unseen_roc_auc": round(unseen_metrics.get("roc_auc", 0.0), 6),
                "test_unseen_accuracy": round(unseen_metrics["accuracy"], 6),
                "test_unseen_clickbait_precision": round(
                    unseen_metrics["clickbait_precision"], 6
                ),
                "test_unseen_clickbait_recall": round(unseen_metrics["clickbait_recall"], 6),
                "test_unseen_clickbait_f1": round(unseen_metrics["clickbait_f1"], 6),
                "test_unseen_non_clickbait_f1": round(unseen_metrics["non_clickbait_f1"], 6),
                "seen_minus_unseen_macro_f1": round(
                    seen_metrics["macro_f1"] - unseen_metrics["macro_f1"], 6
                ),
                "test_seen_preds": rel_seen,
                "test_unseen_preds": rel_unseen,
            }
        )

    dev_agg = _aggregate_seed_metrics(per_seed_details, "dev")
    seen_agg = _aggregate_seed_metrics(per_seed_details, "test_seen")
    unseen_agg = _aggregate_seed_metrics(per_seed_details, "test_unseen")

    summary: dict[str, Any] = {
        "model": "BiLSTM+PhoW2V",
        "config_name": config_name,
        "train_variant": train_variant,
        "train_records": len(train_ds),
        "dev_gold_records": len(dev_ds),
        "test_seen_records": len(test_seen_ds),
        "test_seen_gold_records": len(seen_eval_indices),
        "test_unseen_records": len(test_unseen_ds),
        "test_unseen_gold_records": len(unseen_eval_indices),
        "seeds": seeds,
        "fixed_threshold": fixed_threshold,
        "model_config": model_cfg.to_dict(),
        "hyperparams": train_hp.to_dict(),
        "aggregate_metrics": {
            "dev": dev_agg,
            "test_seen": seen_agg,
            "test_unseen": unseen_agg,
            "seen_minus_unseen_macro_f1_mean": round(
                seen_agg["macro_f1_mean"] - unseen_agg["macro_f1_mean"], 6
            ),
        },
        "per_seed": per_seed_details,
    }

    pd.DataFrame(log_rows).to_csv(reports_dir / "bilstm_training_logs.csv", index=False)
    pd.DataFrame(run_rows).to_csv(reports_dir / "bilstm_runs.csv", index=False)
    (reports_dir / "bilstm_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== BiLSTM + PhoW2V Final Summary (mean ± std across seeds) ===")
    print(
        f"  Dev Macro-F1:         {dev_agg['macro_f1_mean']:.4f} ± {dev_agg['macro_f1_std']:.4f} "
        f"(ROC-AUC: {dev_agg['roc_auc_mean']:.4f})"
    )
    print(
        f"  Test Seen Macro-F1:   {seen_agg['macro_f1_mean']:.4f} ± {seen_agg['macro_f1_std']:.4f} "
        f"(ROC-AUC: {seen_agg['roc_auc_mean']:.4f})"
    )
    print(
        f"  Test Unseen Macro-F1: {unseen_agg['macro_f1_mean']:.4f} ± {unseen_agg['macro_f1_std']:.4f} "
        f"(ROC-AUC: {unseen_agg['roc_auc_mean']:.4f})"
    )
    print(f"  Saved reports to {reports_dir}")
    print(f"  Saved predictions to {preds_dir}")
    return summary


def run_scaling_ablation(
    sequence_dir: Path,
    dev_ds: SequenceDataset,
    test_seen_ds: SequenceDataset,
    test_unseen_ds: SequenceDataset,
    seen_eval_indices: np.ndarray,
    seen_eval_y: np.ndarray,
    unseen_eval_indices: np.ndarray,
    unseen_eval_y: np.ndarray,
    embedding_matrix: np.ndarray,
    model_cfg: BiLSTMConfig,
    train_hp: TrainHyperparams,
    *,
    seeds: list[int],
    scaling_train_seeds: list[int],
    levels: list[float],
    reuse_checkpoints: bool,
    device: str,
    models_dir: Path,
    preds_dir: Path,
    reports_dir: Path,
    config_name: str,
) -> dict[str, Any]:
    if len(scaling_train_seeds) != len(seeds):
        raise ValueError(
            f"scaling_train_seeds ({len(scaling_train_seeds)}) must match seeds ({len(seeds)})"
        )
    assert dev_ds.labels is not None
    y_dev = dev_ds.labels.astype(int)

    torch_device = resolve_device(device)
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Scaling Ablation on 6,400 Subset ({config_name}, levels={levels}, "
        f"subset_seeds={seeds}, train_seeds={scaling_train_seeds}, "
        f"threshold=per-run Dev-calibrated, reuse_checkpoints={reuse_checkpoints}, "
        f"device={torch_device}) ==="
    )

    run_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    per_run_details: list[dict[str, Any]] = []

    for seed, train_seed in zip(seeds, scaling_train_seeds):
        df_base_0 = load_subset(correction_level=0.0, seed=seed)
        base_labels_0 = df_base_0.set_index("record_id")["label"].astype(int).to_dict()
        for level in levels:
            lvl_pct = int(round(level * 100))
            df_sub = load_subset(correction_level=level, seed=seed)
            n_corrected = int(
                sum(
                    int(lbl) != base_labels_0[str(rid)]
                    for rid, lbl in zip(df_sub["record_id"], df_sub["label"])
                )
            )
            sub_ds = load_sequence_split("train", sequence_dir=sequence_dir, labels_df=df_sub)

            subset_seed = seed
            model_id = f"bilstm_lvl{lvl_pct}_s{seed}"
            ckpt_path = models_dir / f"{model_id}.pt"

            if reuse_checkpoints and ckpt_path.exists():
                t0 = time.time()
                model, payload = load_checkpoint(ckpt_path, device=torch_device)
                best_epoch = int(payload["best_epoch"])
                dev_probs = predict_probabilities(model, dev_ds, device=torch_device)
                tau, _ = find_optimal_threshold(y_dev, dev_probs)
                dev_preds = (dev_probs >= tau).astype(int)
                dev_metrics = compute_classification_metrics(
                    y_dev, dev_preds, probabilities=dev_probs
                )
                save_checkpoint(
                    ckpt_path,
                    state_dict=payload["state_dict"],
                    model_config=model_cfg,
                    hyperparams=train_hp,
                    seed=train_seed,
                    best_epoch=best_epoch,
                    optimal_threshold=tau,
                    dev_metrics=dev_metrics,
                )
                elapsed = time.time() - t0
            else:
                print(
                    f"\n--- Level {lvl_pct:3d}% ({n_corrected} corrected) | "
                    f"subset_seed={subset_seed}, train_seed={train_seed} ---"
                )
                t0 = time.time()
                res = train_bilstm_run(
                    sub_ds,
                    dev_ds,
                    model_cfg,
                    train_hp,
                    embedding_matrix=embedding_matrix,
                    seed=train_seed,
                    device=torch_device,
                    fixed_threshold=None,
                    verbose=True,
                )
                elapsed = time.time() - t0
                best_epoch = res.best_epoch
                tau = res.optimal_threshold
                dev_metrics = res.best_dev_metrics

                for entry in res.history:
                    log_rows.append(
                        {
                            "correction_level": level,
                            "subset_seed": subset_seed,
                            "train_seed": train_seed,
                            **entry,
                        }
                    )

                save_checkpoint(
                    ckpt_path,
                    state_dict=res.best_state_dict,
                    model_config=model_cfg,
                    hyperparams=train_hp,
                    seed=train_seed,
                    best_epoch=best_epoch,
                    optimal_threshold=tau,
                    dev_metrics=dev_metrics,
                )

                model = BiLSTMClassifier(model_cfg).to(torch_device)
                model.load_state_dict(res.best_state_dict)
                model.eval()

            seen_probs = predict_probabilities(model, test_seen_ds, device=torch_device)
            seen_preds = (seen_probs >= tau).astype(int)
            unseen_probs = predict_probabilities(model, test_unseen_ds, device=torch_device)
            unseen_preds = (unseen_probs >= tau).astype(int)

            seen_metrics = compute_classification_metrics(
                seen_eval_y,
                seen_preds[seen_eval_indices],
                probabilities=seen_probs[seen_eval_indices],
            )
            unseen_metrics = compute_classification_metrics(
                unseen_eval_y,
                unseen_preds[unseen_eval_indices],
                probabilities=unseen_probs[unseen_eval_indices],
            )

            seen_pred_path = preds_dir / f"{model_id}_test_seen.csv"
            unseen_pred_path = preds_dir / f"{model_id}_test_unseen.csv"
            _export_predictions(seen_pred_path, test_seen_ds.record_id, seen_preds, seen_probs)
            _export_predictions(
                unseen_pred_path, test_unseen_ds.record_id, unseen_preds, unseen_probs
            )

            print(
                f"  Lvl {lvl_pct:3d}% | Seed {seed} ({elapsed:.1f}s) | epoch={best_epoch} | tau={tau:.2f} | "
                f"Dev F1={dev_metrics['macro_f1']:.4f} | "
                f"Seen F1={seen_metrics['macro_f1']:.4f} | "
                f"Unseen F1={unseen_metrics['macro_f1']:.4f}"
            )

            rel_seen = (
                str(seen_pred_path.relative_to(ROOT))
                if seen_pred_path.is_relative_to(ROOT)
                else str(seen_pred_path)
            )
            rel_unseen = (
                str(unseen_pred_path.relative_to(ROOT))
                if unseen_pred_path.is_relative_to(ROOT)
                else str(unseen_pred_path)
            )

            run_rows.append(
                {
                    "model": "BiLSTM+PhoW2V",
                    "config_name": config_name,
                    "correction_level": level,
                    "n_corrected": n_corrected,
                    "subset_seed": subset_seed,
                    "train_seed": train_seed,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "optimal_threshold": tau,
                    "fit_time_sec": round(elapsed, 2),
                    "macro_f1": round(dev_metrics["macro_f1"], 6),
                    "roc_auc": round(dev_metrics.get("roc_auc", 0.0), 6),
                    "accuracy": round(dev_metrics["accuracy"], 6),
                    "clickbait_precision": round(dev_metrics["clickbait_precision"], 6),
                    "clickbait_recall": round(dev_metrics["clickbait_recall"], 6),
                    "clickbait_f1": round(dev_metrics["clickbait_f1"], 6),
                    "test_seen_macro_f1": round(seen_metrics["macro_f1"], 6),
                    "test_seen_roc_auc": round(seen_metrics.get("roc_auc", 0.0), 6),
                    "test_seen_accuracy": round(seen_metrics["accuracy"], 6),
                    "test_seen_clickbait_precision": round(
                        seen_metrics["clickbait_precision"], 6
                    ),
                    "test_seen_clickbait_recall": round(seen_metrics["clickbait_recall"], 6),
                    "test_seen_clickbait_f1": round(seen_metrics["clickbait_f1"], 6),
                    "test_unseen_macro_f1": round(unseen_metrics["macro_f1"], 6),
                    "test_unseen_roc_auc": round(unseen_metrics.get("roc_auc", 0.0), 6),
                    "test_unseen_accuracy": round(unseen_metrics["accuracy"], 6),
                    "test_unseen_clickbait_precision": round(
                        unseen_metrics["clickbait_precision"], 6
                    ),
                    "test_unseen_clickbait_recall": round(unseen_metrics["clickbait_recall"], 6),
                    "test_unseen_clickbait_f1": round(unseen_metrics["clickbait_f1"], 6),
                    "test_seen_preds": rel_seen,
                    "test_unseen_preds": rel_unseen,
                }
            )
            per_run_details.append(
                {
                    "correction_level": level,
                    "n_corrected": n_corrected,
                    "subset_seed": subset_seed,
                    "train_seed": train_seed,
                    "best_epoch": best_epoch,
                    "optimal_threshold": tau,
                    "dev": dev_metrics,
                    "test_seen": seen_metrics,
                    "test_unseen": unseen_metrics,
                }
            )

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(reports_dir / "bilstm_scaling_runs.csv", index=False)
    if log_rows:
        pd.DataFrame(log_rows).to_csv(reports_dir / "bilstm_scaling_logs.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for level, grp in df_runs.groupby("correction_level", sort=True):
        ddof = 1 if len(grp) > 1 else 0
        summary_rows.append(
            {
                "model": "BiLSTM+PhoW2V",
                "correction_level": float(level),
                "n_corrected": int(round(grp["n_corrected"].mean())),
                "n_seeds": len(grp),
                "macro_f1_mean": float(grp["macro_f1"].mean()),
                "macro_f1_std": float(grp["macro_f1"].std(ddof=ddof)),
                "accuracy_mean": float(grp["accuracy"].mean()),
                "accuracy_std": float(grp["accuracy"].std(ddof=ddof)),
                "clickbait_f1_mean": float(grp["clickbait_f1"].mean()),
                "clickbait_f1_std": float(grp["clickbait_f1"].std(ddof=ddof)),
                "test_seen_macro_f1_mean": float(grp["test_seen_macro_f1"].mean()),
                "test_seen_macro_f1_std": float(grp["test_seen_macro_f1"].std(ddof=ddof)),
                "test_seen_accuracy_mean": float(grp["test_seen_accuracy"].mean()),
                "test_seen_accuracy_std": float(grp["test_seen_accuracy"].std(ddof=ddof)),
                "test_seen_clickbait_f1_mean": float(grp["test_seen_clickbait_f1"].mean()),
                "test_seen_clickbait_f1_std": float(grp["test_seen_clickbait_f1"].std(ddof=ddof)),
                "test_unseen_macro_f1_mean": float(grp["test_unseen_macro_f1"].mean()),
                "test_unseen_macro_f1_std": float(grp["test_unseen_macro_f1"].std(ddof=ddof)),
                "test_unseen_accuracy_mean": float(grp["test_unseen_accuracy"].mean()),
                "test_unseen_accuracy_std": float(grp["test_unseen_accuracy"].std(ddof=ddof)),
                "test_unseen_clickbait_f1_mean": float(grp["test_unseen_clickbait_f1"].mean()),
                "test_unseen_clickbait_f1_std": float(
                    grp["test_unseen_clickbait_f1"].std(ddof=ddof)
                ),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(reports_dir / "bilstm_scaling_summary.csv", index=False)

    summary_payload = {
        "model": "BiLSTM+PhoW2V",
        "config_name": config_name,
        "subset_records": 6400,
        "levels": levels,
        "seeds": seeds,
        "scaling_train_seeds": scaling_train_seeds,
        "threshold_policy": "per_run_dev_calibrated",
        "model_config": model_cfg.to_dict(),
        "hyperparams": train_hp.to_dict(),
        "summary_by_level": summary_rows,
        "per_run": per_run_details,
    }
    (reports_dir / "bilstm_scaling_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== BiLSTM + PhoW2V Scaling Ablation Summary (mean ± std across seeds) ===")
    for row in summary_rows:
        lvl_pct = int(round(row["correction_level"] * 100))
        print(
            f"  Lvl {lvl_pct:3d}% ({row['n_corrected']:4d} flips) | "
            f"Dev: {row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} | "
            f"Seen: {row['test_seen_macro_f1_mean']:.4f} ± {row['test_seen_macro_f1_std']:.4f} | "
            f"Unseen: {row['test_unseen_macro_f1_mean']:.4f} ± {row['test_unseen_macro_f1_std']:.4f}"
        )
    print(f"  Saved scaling reports to {reports_dir}")
    print(f"  Saved scaling predictions to {preds_dir}")
    return summary_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune, train, and evaluate BiLSTM + PhoW2V.")
    parser.add_argument(
        "--mode",
        choices=["all", "tune", "train", "scaling"],
        default="all",
        help="'tune': Dev-only search; 'train': 3-seed full run; 'scaling': 0-100%% subset ablation; 'all': tune then train.",
    )
    parser.add_argument(
        "--sequence-dir",
        type=Path,
        default=ROOT / "data/processed/sequence",
    )
    parser.add_argument(
        "--train-variant",
        choices=["full_corrected", "llm_raw"],
        default="full_corrected",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config (e.g. reports/dl/bilstm_best_config.json) for --mode train/scaling.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="2026,42,123",
        help="Comma-separated seeds for final evaluation or subset selection in scaling.",
    )
    parser.add_argument(
        "--tuning-seeds",
        type=str,
        default="2026,42",
        help="Comma-separated seeds for multi-seed Dev-only hyperparameter tuning.",
    )
    parser.add_argument(
        "--scaling-train-seeds",
        type=str,
        default="101,202,303",
        help="Comma-separated training seeds paired with --seeds in --mode scaling (decouples train_seed from subset_seed per §7.2).",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated correction levels for --mode scaling.",
    )
    parser.add_argument(
        "--reuse-checkpoints",
        action="store_true",
        help="In --mode scaling, re-evaluate existing checkpoints in --models-dir with Dev-calibrated thresholds instead of retraining.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device: auto, cpu, mps, or cuda.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / "models/bilstm",
    )
    parser.add_argument(
        "--preds-dir",
        type=Path,
        default=ROOT / "predictions",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "reports/dl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embedding_path = args.sequence_dir / "embedding_matrix.npy"
    if not embedding_path.exists():
        raise FileNotFoundError(
            f"PhoW2V embedding matrix not found at {embedding_path}. "
            "Run scripts/build_sequence_features.py with --embeddings-path first."
        )

    embedding_matrix = np.load(embedding_path).astype(np.float32)
    vocab_size, embedding_dim = embedding_matrix.shape
    print(f"Loaded PhoW2V embedding matrix: shape={embedding_matrix.shape}")

    df_train = load_train_set(variant=args.train_variant)
    df_dev = load_dev(include_gold=True)
    train_ds = load_sequence_split("train", sequence_dir=args.sequence_dir, labels_df=df_train)
    dev_ds = load_sequence_split("dev", sequence_dir=args.sequence_dir, labels_df=df_dev)
    print(f"Loaded sequence splits: train={len(train_ds)}, dev_gold={len(dev_ds)}")

    best_payload: dict[str, Any] | None = None
    if args.mode in ("tune", "all"):
        tuning_seeds = [int(s.strip()) for s in args.tuning_seeds.split(",") if s.strip()]
        best_payload = run_tuning(
            train_ds,
            dev_ds,
            embedding_matrix,
            tuning_seeds=tuning_seeds,
            device=args.device,
            reports_dir=args.reports_dir,
        )
        if args.mode == "tune":
            return

    if best_payload is None:
        config_path = args.config or (args.reports_dir / "bilstm_best_config.json")
        if config_path.exists():
            best_payload = json.loads(config_path.read_text(encoding="utf-8"))
            print(f"Loaded model config from {config_path}")
        else:
            default_cand = default_tuning_candidates()[0]
            best_payload = {
                "selected_candidate": default_cand["name"],
                "optimal_threshold": None,
                "model_config": {
                    "vocab_size": vocab_size,
                    "embedding_dim": embedding_dim,
                    **default_cand["model"],
                },
                "hyperparams": default_cand["train"],
            }
            print("No saved best config found; using default candidate configuration.")

    model_cfg = BiLSTMConfig.from_dict(best_payload["model_config"])
    if model_cfg.vocab_size != vocab_size or model_cfg.embedding_dim != embedding_dim:
        raise ValueError(
            f"Config embedding shape ({model_cfg.vocab_size}, {model_cfg.embedding_dim}) does not "
            f"match {embedding_path} ({vocab_size}, {embedding_dim}). "
            "Re-run with --mode tune (or --mode all) after updating preprocessing."
        )

    train_hp = TrainHyperparams.from_dict(best_payload["hyperparams"])
    config_name = str(best_payload.get("selected_candidate", "custom"))
    fixed_threshold = (
        float(best_payload["optimal_threshold"])
        if best_payload.get("optimal_threshold") is not None
        else None
    )

    test_seen_ds = load_sequence_split("test_seen", sequence_dir=args.sequence_dir)
    test_unseen_ds = load_sequence_split("test_unseen", sequence_dir=args.sequence_dir)

    df_test_seen_gold = load_test("seen", include_gold=True)
    df_test_unseen_gold = load_test("unseen", include_gold=True)
    seen_eval_indices, seen_eval_y = _align_gold_mask(test_seen_ds, df_test_seen_gold)
    unseen_eval_indices, unseen_eval_y = _align_gold_mask(test_unseen_ds, df_test_unseen_gold)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "scaling":
        levels = [float(lvl.strip()) for lvl in args.levels.split(",") if lvl.strip()]
        scaling_train_seeds = [
            int(s.strip()) for s in args.scaling_train_seeds.split(",") if s.strip()
        ]
        run_scaling_ablation(
            args.sequence_dir,
            dev_ds,
            test_seen_ds,
            test_unseen_ds,
            seen_eval_indices,
            seen_eval_y,
            unseen_eval_indices,
            unseen_eval_y,
            embedding_matrix,
            model_cfg,
            train_hp,
            seeds=seeds,
            scaling_train_seeds=scaling_train_seeds,
            levels=levels,
            reuse_checkpoints=args.reuse_checkpoints,
            device=args.device,
            models_dir=args.models_dir,
            preds_dir=args.preds_dir,
            reports_dir=args.reports_dir,
            config_name=config_name,
        )
        return

    run_final_training(
        train_ds,
        dev_ds,
        test_seen_ds,
        test_unseen_ds,
        seen_eval_indices,
        seen_eval_y,
        unseen_eval_indices,
        unseen_eval_y,
        embedding_matrix,
        model_cfg,
        train_hp,
        seeds=seeds,
        fixed_threshold=fixed_threshold,
        device=args.device,
        models_dir=args.models_dir,
        preds_dir=args.preds_dir,
        reports_dir=args.reports_dir,
        config_name=config_name,
        train_variant=args.train_variant,
    )


if __name__ == "__main__":
    main()
