from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

DEFAULT_MODEL_NAME = "vinai/phobert-large"
PHOBERT_MAX_TOKENS = 256
NO_DECAY_KEYS = ("bias", "LayerNorm.weight", "LayerNorm.bias")
INFERENCE_CONFIG_NAME = "p8_inference_config.json"
CLASS_WEIGHT_OPTIONS = (None, "balanced")


@dataclass(frozen=True)
class PhoBERTConfig:
    model_name: str = DEFAULT_MODEL_NAME
    num_labels: int = 2
    length_percentile: float = 99.0
    max_length_cap: int = PHOBERT_MAX_TOKENS

    def __post_init__(self) -> None:
        if self.num_labels != 2:
            raise ValueError("only binary classification (num_labels=2) is supported")
        if not 0.0 < self.length_percentile <= 100.0:
            raise ValueError("length_percentile must be in (0, 100]")
        if not 8 <= self.max_length_cap <= PHOBERT_MAX_TOKENS:
            raise ValueError(f"max_length_cap must be in [8, {PHOBERT_MAX_TOKENS}]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PhoBERTConfig":
        return cls(**payload)


@dataclass(frozen=True)
class PhoBERTTrainConfig:

    lr: float = 2e-5
    class_weight: str | None = None
    epochs: int = 5
    batch_size: int = 32
    grad_accum: int = 1
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    eval_interval_epochs: float = 0.5
    eval_batch_size: int = 128
    threshold_start: float = 0.25
    threshold_stop: float = 0.75
    threshold_step: float = 0.01

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.class_weight not in CLASS_WEIGHT_OPTIONS:
            raise ValueError(f"class_weight must be one of {CLASS_WEIGHT_OPTIONS}")
        if min(self.epochs, self.batch_size, self.grad_accum, self.eval_batch_size) < 1:
            raise ValueError("epochs, batch_size, grad_accum and eval_batch_size must be positive")
        if self.weight_decay < 0 or not 0 <= self.warmup_ratio < 1 or self.max_grad_norm <= 0:
            raise ValueError("invalid weight_decay, warmup_ratio or max_grad_norm")
        if not 0 < self.eval_interval_epochs <= 1:
            raise ValueError("eval_interval_epochs must be in (0, 1]")
        if not 0 < self.threshold_start < self.threshold_stop < 1 or self.threshold_step <= 0:
            raise ValueError("invalid threshold grid")

    @property
    def threshold_grid(self) -> dict[str, float]:
        return {"start": self.threshold_start, "stop": self.threshold_stop, "step": self.threshold_step}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PhoBERTTrainConfig":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in payload.items() if k in known})


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    if isinstance(name, torch.device):
        return name
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def amp_dtype_for(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def load_pretrained_classifier(model_name: str = DEFAULT_MODEL_NAME, num_labels: int = 2) -> nn.Module:
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)


_SEGMENTER = None


def load_vncorenlp_segmenter(save_dir: str | Path):
    global _SEGMENTER
    if _SEGMENTER is None:
        import py_vncorenlp

        save_dir = Path(save_dir)
        cwd = os.getcwd()
        try:
            if not (save_dir / "VnCoreNLP-1.2.jar").exists():
                if save_dir.exists():
                    shutil.rmtree(save_dir)
                save_dir.mkdir(parents=True)
                py_vncorenlp.download_model(save_dir=str(save_dir))
            _SEGMENTER = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(save_dir))
        finally:
            os.chdir(cwd)
    return _SEGMENTER


def segment_titles(texts: Sequence[str], segmenter) -> list[str]:
    return [" ".join(segmenter.word_segment(t)) if t else "" for t in texts]


def encode_titles(tokenizer, texts: Sequence[str]) -> list[list[int]]:
    return [tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"] for t in texts]


def choose_max_length(lengths: Sequence[int], percentile: float = 99.0,
                      cap: int = PHOBERT_MAX_TOKENS, multiple: int = 8) -> int:
    p = float(np.percentile(np.asarray(lengths, dtype=float), percentile))
    return int(min(cap, math.ceil(p / multiple) * multiple))


def truncate_ids(ids: Sequence[int], max_length: int) -> list[int]:
    ids = list(ids)
    return ids if len(ids) <= max_length else ids[:max_length - 1] + [ids[-1]]


class TitleDataset(Dataset):
    def __init__(self, input_ids: Sequence[Sequence[int]], labels: Sequence[int] | None = None) -> None:
        self.input_ids = [list(x) for x in input_ids]
        self.labels = None if labels is None else [int(x) for x in labels]
        if self.labels is not None and len(self.labels) != len(self.input_ids):
            raise ValueError("input_ids and labels must have the same length")

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item: dict[str, Any] = {"input_ids": self.input_ids[i]}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


class PadCollator:

    def __init__(self, pad_id: int) -> None:
        self.pad_id = int(pad_id)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        n, width = len(batch), max(len(b["input_ids"]) for b in batch)
        ids = torch.full((n, width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b["input_ids"])] = torch.tensor(b["input_ids"], dtype=torch.long)
            mask[i, :len(b["input_ids"])] = 1
        out = {"input_ids": ids, "attention_mask": mask}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
        return out


def binary_metrics(y_true, prob, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)), "threshold": float(threshold),
        "macro_f1": float(f.mean()), "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "clickbait_precision": float(p[1]), "clickbait_recall": float(r[1]), "clickbait_f1": float(f[1]),
        "non_clickbait_precision": float(p[0]), "non_clickbait_recall": float(r[0]), "non_clickbait_f1": float(f[0]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def find_threshold(y_true, prob, start: float = 0.25, stop: float = 0.75, step: float = 0.01) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(start, stop + step / 2, step), 4):
        f1 = binary_metrics(y_true, prob, t)["macro_f1"]
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f1 = float(t), f1
    return best_t


def macro_f1_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    tp = ((p == 1) & (y == 1)).sum(-1); tn = ((p == 0) & (y == 0)).sum(-1)
    fp = ((p == 1) & (y == 0)).sum(-1); fn = ((p == 0) & (y == 1)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f0 = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (f1 + f0) / 2


def paired_bootstrap(y, pred_a, pred_b, n_boot: int = 2000, seed: int = 2026) -> dict[str, Any]:
    y, pa, pb = (np.asarray(v, dtype=int) for v in (y, pred_a, pred_b))
    idx = np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y)))
    diff = macro_f1_rows(y[idx], pa[idx]) - macro_f1_rows(y[idx], pb[idx])
    fa, fb = float(macro_f1_rows(y, pa)), float(macro_f1_rows(y, pb))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return {"n_common": int(len(y)), "macro_f1_a": fa, "macro_f1_b": fb, "delta_macro_f1": fa - fb,
            "ci_low": float(lo), "ci_high": float(hi), "p_value_approx": float(p),
            "significant_95": bool(lo > 0 or hi < 0)}


def compute_class_weights(labels, mode: str | None) -> np.ndarray | None:
    if mode is None:
        return None
    if mode != "balanced":
        raise ValueError(f"unknown class_weight mode: {mode}")
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=2)
    return (len(labels) / (2.0 * counts)).astype(np.float32)


def build_optimizer(model: nn.Module, config: PhoBERTTrainConfig) -> torch.optim.Optimizer:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in named if not any(k in n for k in NO_DECAY_KEYS)], "weight_decay": config.weight_decay},
        {"params": [p for n, p in named if any(k in n for k in NO_DECAY_KEYS)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.lr)


@torch.no_grad()
def predict_probs(model: nn.Module, input_ids: Sequence[Sequence[int]], *, device: torch.device, pad_id: int,
                  amp_dtype: torch.dtype | None = None, batch_size: int = 128) -> np.ndarray:
    model.eval()
    loader = DataLoader(TitleDataset(input_ids), batch_size=batch_size, shuffle=False, collate_fn=PadCollator(pad_id))
    out = []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def train_model(
    model_factory: Callable[[], nn.Module],
    train_ids: Sequence[Sequence[int]],
    train_labels,
    dev_ids: Sequence[Sequence[int]],
    dev_labels,
    config: PhoBERTTrainConfig,
    *,
    seed: int,
    device: torch.device,
    pad_id: int,
    amp_dtype: torch.dtype | None = None,
    num_workers: int = 0,
    tag: str = "",
    verbose: bool = True,
) -> tuple[nn.Module, dict[str, Any], pd.DataFrame]:
    from transformers import get_cosine_schedule_with_warmup

    set_seed(seed)
    train_labels = np.asarray(train_labels, dtype=int)
    dev_labels = np.asarray(dev_labels, dtype=int)
    model = model_factory().to(device)

    gen = torch.Generator(); gen.manual_seed(seed)
    loader = DataLoader(TitleDataset(train_ids, train_labels), batch_size=config.batch_size, shuffle=True,
                        generator=gen, collate_fn=PadCollator(pad_id), num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    class_weights = compute_class_weights(train_labels, config.class_weight)
    criterion = nn.CrossEntropyLoss(
        weight=None if class_weights is None else torch.tensor(class_weights, device=device))

    optimizer = build_optimizer(model, config)
    updates_per_epoch = math.ceil(len(loader) / config.grad_accum)
    total_updates = updates_per_epoch * config.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(round(config.warmup_ratio * total_updates)), total_updates)
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype == torch.float16))
    eval_every = max(1, int(round(updates_per_epoch * config.eval_interval_epochs)))

    best: dict[str, Any] = {"f1": -1.0, "state": None, "epoch": 0.0, "step": 0}
    history: list[dict[str, Any]] = []
    step, t0 = 0, time.time()

    def evaluate(epoch_f: float, train_loss: float) -> None:
        prob = predict_probs(model, dev_ids, device=device, pad_id=pad_id, amp_dtype=amp_dtype,
                             batch_size=config.eval_batch_size)
        m = binary_metrics(dev_labels, prob, 0.5)
        is_best = m["macro_f1"] > best["f1"] + 1e-12
        if is_best:
            best.update(f1=m["macro_f1"], epoch=epoch_f, step=step,
                        state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
        history.append({"step": step, "epoch": round(epoch_f, 4), "train_loss": train_loss,
                        "dev_macro_f1_050": m["macro_f1"], "dev_accuracy_050": m["accuracy"],
                        "dev_clickbait_f1_050": m["clickbait_f1"], "is_best": is_best,
                        "elapsed_sec": round(time.time() - t0, 1)})
        if verbose:
            print(f"  {tag} epoch {epoch_f:4.2f} | train loss {train_loss:.4f} | dev macro-F1@0.5 {m['macro_f1']:.4f}"
                  + ("  *best" if is_best else ""))
        model.train()

    for epoch in range(config.epochs):
        model.train()
        loss_sum, n_seen, updates_this_epoch = 0.0, 0, 0
        for bi, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = criterion(logits.float(), batch["labels"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{tag}: non-finite loss at step {step}; try a lower learning rate")
            scaler.scale(loss / config.grad_accum).backward()
            loss_sum += loss.item() * len(batch["labels"]); n_seen += len(batch["labels"])
            if (bi + 1) % config.grad_accum == 0 or bi + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1; updates_this_epoch += 1
                epoch_end = bi + 1 == len(loader)
                mid = (updates_this_epoch % eval_every == 0
                       and updates_per_epoch - updates_this_epoch >= eval_every // 2)
                if mid or epoch_end:
                    evaluate(epoch + updates_this_epoch / updates_per_epoch, loss_sum / max(n_seen, 1))

    if best["state"] is None:
        raise RuntimeError(f"{tag}: training did not produce a model state")
    model.load_state_dict(best["state"])
    model.eval()
    if verbose and best["f1"] < 0.5:
        print(f"  WARNING {tag}: best dev macro-F1@0.5 = {best['f1']:.3f}. The run may have collapsed "
              "to one class (a known PhoBERT-large instability); consider a lower lr.")
    info = {"best_epoch": best["epoch"], "best_step": best["step"], "best_dev_macro_f1_050": best["f1"],
            "train_seconds": round(time.time() - t0, 1), "total_updates": total_updates,
            "class_weights": None if class_weights is None else class_weights.tolist()}
    del optimizer, scheduler, best["state"]
    return model, info, pd.DataFrame(history)


def save_checkpoint(path: str | Path, model: nn.Module, *, tokenizer=None, dtype: torch.dtype = torch.float16,
                    inference_config: dict[str, Any] | None = None) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    model.to(dtype).save_pretrained(out, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(out)
    (out / INFERENCE_CONFIG_NAME).write_text(
        json.dumps(inference_config or {}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def load_checkpoint(path: str | Path, *, device: str | torch.device = "cpu",
                    load_tokenizer_files: bool = True) -> tuple[nn.Module, Any, dict[str, Any]]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(resolve_device(device))
    model.eval()
    tokenizer = None
    if load_tokenizer_files and (path / "tokenizer_config.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(path)
    cfg_path = path / INFERENCE_CONFIG_NAME
    inference_config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    return model, tokenizer, inference_config
