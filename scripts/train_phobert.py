from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_project.correction.loader import load_dataset, load_dev, load_subset, load_train_set
from ds_project.modeling.phobert import (
    DEFAULT_MODEL_NAME,
    PhoBERTConfig,
    PhoBERTTrainConfig,
    amp_dtype_for,
    binary_metrics,
    choose_max_length,
    encode_titles,
    find_threshold,
    load_pretrained_classifier,
    load_tokenizer,
    load_vncorenlp_segmenter,
    paired_bootstrap,
    predict_probs,
    resolve_device,
    save_checkpoint,
    segment_titles,
    train_model,
    truncate_ids,
)
from ds_project.modeling.sequence import normalize_title

MODEL_TAG = "phobertlarge"
MODEL_FAMILY = "PhoBERT-large"
FEATURES_DIM = 1024
INPUT_FIELD = "title"
EVAL_SPLITS = ("dev", "test_seen", "test_unseen")
METRIC_COLS = ["macro_f1", "roc_auc", "accuracy", "clickbait_precision", "clickbait_recall", "clickbait_f1",
               "non_clickbait_precision", "non_clickbait_recall", "non_clickbait_f1", "tn", "fp", "fn", "tp"]
PRETTY = {"logisticregression": "Logistic Regression", "linearsvm": "Linear SVM", "randomforest": "Random Forest",
          "xgboost": "XGBoost", "bilstm": "BiLSTM + PhoW2V", "bigru": "BiGRU + PhoW2V", "textcnn": "TextCNN + PhoW2V",
          "xlmrlarge": "XLM-R-large", "phobertlarge": "PhoBERT-large"}
PRED_RE = re.compile(r"^(?P<fam>[a-z0-9]+?)_(?P<cohort>full_train|lvl(?P<lvl>\d+))(?:_s(?P<seed>\d+))?"
                     r"_(?P<split>test_seen|test_unseen)\.csv$")


def _json_default(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, Path): return str(o)
    if isinstance(o, torch.dtype): return str(o)
    raise TypeError(type(o))


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if pd.isna(v):
                return ""
            return f"{v:.0e}" if 0 < abs(v) < 1e-3 else f"{v:.{digits}f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def git(*args, check=True):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({r.returncode}):\n{out}")
    return r.returncode, out


def _csv_list(value: str, cast):
    return [cast(v.strip()) for v in value.split(",") if v.strip()]


def _class_weight(v: str | None):
    return None if v in (None, "", "none", "None") else v


def make_paths(out_root: Path) -> SimpleNamespace:
    p = SimpleNamespace(
        root=out_root,
        pred=out_root / "predictions",
        report=out_root / "reports" / "phobert",
        fig=out_root / "reports" / "figures" / "phobert",
        ckpt=out_root / "models" / "phobert",
        seg=out_root / "data" / "processed" / "phobert",
    )
    p.runs, p.p6, p.baseline = p.report / "runs", p.report / "predictions_p6", p.report / "baselines_from_branches"
    for d in (p.pred, p.report, p.runs, p.p6, p.baseline, p.fig, p.ckpt, p.seg):
        d.mkdir(parents=True, exist_ok=True)
    return p


def load_data(ctx) -> None:
    ctx.dataset = load_dataset()
    ctx.train_full = load_train_set("full_corrected")
    dev = load_dev(include_gold=True)

    gold_dir = ROOT / "data" / "annotations" / "human" / "gold"
    parts = []
    for split, fname in [("dev", "dev_gold.csv"), ("test_seen", "test_gold_seen.csv"), ("test_unseen", "test_gold_unseen.csv")]:
        g = pd.read_csv(gold_dir / fname, encoding="utf-8-sig").dropna(subset=["record_id", "final_label"])
        g["split"] = split
        parts.append(g)
    gold = pd.concat(parts, ignore_index=True)
    gold["label"] = gold["final_label"].astype(int)
    gold["needs_adjudication"] = gold["needs_adjudication"].astype(str).str.lower().eq("true")
    gold = gold.merge(ctx.dataset[["record_id", "source", "outlet_group", "category", "title"]], on="record_id", how="left")
    ctx.gold = gold[["record_id", "split", "label", "needs_adjudication", "source", "outlet_group", "category", "title"]]

    ctx.split_ids = {s: ctx.dataset.loc[ctx.dataset["split"] == s, "record_id"].tolist() for s in EVAL_SPLITS}
    ctx.dev_ids = dev["record_id"].tolist()
    ctx.dev_y = dev["label"].to_numpy(dtype=int)

    cm = pd.read_csv(ROOT / "data" / "manifests" / "correction_manifest.csv")
    cm["was_corrected"] = cm["was_corrected"].astype(str).str.lower().eq("true")
    ctx.n_corrected = {(int(s), round(float(l), 2)): int(n)
                       for (s, l), n in cm.groupby(["seed", "correction_level"])["was_corrected"].sum().items()}

    checks = pd.DataFrame([
        ("train (full corrected)", len(ctx.train_full), 20000),
        ("train clickbait labels", int(ctx.train_full["label"].sum()), 7798),
        ("dev with gold", len(dev), 1395),
        ("test_seen records / gold", f"{len(ctx.split_ids['test_seen'])} / {(ctx.gold.split == 'test_seen').sum()}", "1000 / 998"),
        ("test_unseen records / gold", f"{len(ctx.split_ids['test_unseen'])} / {(ctx.gold.split == 'test_unseen').sum()}", "1200 / 1194"),
        ("corrected labels at 100% (seed 2026)", ctx.n_corrected.get((2026, 1.0)), 1325),
    ], columns=["check", "found", "expected (from P4/P3 reports)"])
    print(checks.to_string(index=False))
    assert ctx.train_full["label"].isin([0, 1]).all(), "train labels must be 0/1"
    assert set(ctx.dev_ids) <= set(ctx.split_ids["dev"])
    assert ctx.gold["source"].notna().all(), "every gold record must exist in dataset.csv"


def preprocess(ctx, args) -> None:
    seg_path = ctx.paths.seg / "segmented_titles.csv"
    seg_df = ctx.dataset[["record_id", "split", "title"]].copy()
    seg_df["title_norm"] = seg_df["title"].map(lambda t: normalize_title(t) if isinstance(t, str) else "")

    cache_ok = False
    if seg_path.exists():
        cached = pd.read_csv(seg_path, keep_default_na=False)
        merged = seg_df.merge(cached[["record_id", "title_norm", "title_seg"]], on="record_id", how="left", suffixes=("", "_c"))
        cache_ok = merged["title_seg"].notna().all() and (merged["title_norm"] == merged["title_norm_c"]).all()
        if cache_ok:
            seg_df = merged.drop(columns=["title_norm_c"])
            print(f"Loaded cached segmentation: {seg_path}")
    if not cache_ok:
        t0 = time.time()
        seg_df["title_seg"] = segment_titles(seg_df["title_norm"].tolist(), load_vncorenlp_segmenter(args.vncorenlp_dir))
        seg_df[["record_id", "split", "title", "title_norm", "title_seg"]].to_csv(seg_path, index=False, encoding="utf-8")
        print(f"Segmented {len(seg_df):,} titles in {time.time() - t0:.0f}s -> {seg_path}")

    import transformers
    ctx.versions = {"python": sys.version.split()[0], "torch": torch.__version__,
                    "transformers": getattr(transformers, "__version__", "?"), "pandas": pd.__version__}
    ctx.tokenizer = load_tokenizer(ctx.model_config.model_name)
    ctx.pad_id = ctx.tokenizer.pad_token_id

    full_ids = dict(zip(seg_df["record_id"], encode_titles(ctx.tokenizer, seg_df["title_seg"].tolist())))
    len_df = seg_df[["record_id", "split"]].copy()
    len_df["n_tokens"] = len_df["record_id"].map(lambda r: len(full_ids[r]))
    train_dev_lengths = len_df.loc[len_df.split.isin(["train", "dev"]), "n_tokens"]
    ctx.p_train_dev = float(np.percentile(train_dev_lengths, ctx.model_config.length_percentile))
    ctx.max_length = choose_max_length(train_dev_lengths, ctx.model_config.length_percentile, ctx.model_config.max_length_cap)
    ctx.enc = {rid: truncate_ids(ids, ctx.max_length) for rid, ids in full_ids.items()}
    ctx.len_df = len_df

    ctx.length_stats = (len_df.groupby("split")["n_tokens"]
                        .agg(count="count", min="min", median="median",
                             p95=lambda s: s.quantile(.95), p99=lambda s: s.quantile(.99), max="max")
                        .assign(truncation_rate=len_df.assign(t=len_df.n_tokens > ctx.max_length).groupby("split")["t"].mean())
                        .reindex(["train", "dev", "test_seen", "test_unseen"]))
    unk_rate = np.mean([tok == ctx.tokenizer.unk_token_id for ids in ctx.enc.values() for tok in ids])
    write_json(ctx.paths.report / "phobert_preprocessing_report.json", {
        "model_name": ctx.model_config.model_name, "input_field": INPUT_FIELD,
        "normalisation": "ds_project.modeling.sequence.normalize_title (NFC, invisible chars, whitespace, VinAI tone normalisation); case and punctuation preserved",
        "word_segmenter": "VnCoreNLP RDRSegmenter via py_vncorenlp (annotators=['wseg'])",
        "length_unit": "PhoBERT BPE tokens incl. <s> and </s>",
        "max_length_rule": f"p{ctx.model_config.length_percentile:g} of train+dev, rounded up to a multiple of 8, cap {ctx.model_config.max_length_cap}",
        "p_train_dev": ctx.p_train_dev, "max_length": ctx.max_length, "unk_token_rate": float(unk_rate),
        "length_stats": ctx.length_stats.reset_index().to_dict(orient="records"),
    })
    print(f"max_length = {ctx.max_length}  (p{ctx.model_config.length_percentile:g} train+dev = {ctx.p_train_dev:.1f});  "
          f"<unk> rate = {unk_rate:.4%}")
    print(ctx.length_stats.round(4).to_string())


def build_context(args) -> SimpleNamespace:
    ctx = SimpleNamespace(args=args)
    ctx.paths = make_paths(Path(args.output_root).resolve())
    ctx.model_config = PhoBERTConfig(model_name=args.model_name)
    ctx.device = resolve_device(args.device)
    ctx.amp_dtype = amp_dtype_for(ctx.device)
    ctx.gpu_name = torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else "cpu"
    print("device:", ctx.device, "| amp:", ctx.amp_dtype, "| gpu:", ctx.gpu_name)
    if ctx.device.type != "cuda":
        print("WARNING: no GPU. PhoBERT-large on CPU is far too slow for the real runs.")
    print("OUTPUT_ROOT:", ctx.paths.root)
    load_data(ctx)
    preprocess(ctx, args)
    return ctx


def rel(ctx, p) -> str:
    try:
        return Path(p).relative_to(ctx.paths.root).as_posix()
    except ValueError:
        return Path(p).as_posix()


def evaluate_probs(ctx, prob_df, threshold):
    m = prob_df.merge(ctx.gold[["record_id", "split", "label"]], on=["record_id", "split"], how="inner")
    out, out050 = {}, {}
    for s, g in m.groupby("split"):
        out[s] = binary_metrics(g["label"], g["prob"], threshold)
        out050[s] = binary_metrics(g["label"], g["prob"], 0.5)
    return out, out050


def write_predictions(ctx, run_id, prob_df, threshold, label_version, seed):
    paths = {}
    pred = (prob_df["prob"] >= threshold).astype(int)
    for s in ("test_seen", "test_unseen"):
        sel = prob_df["split"] == s
        if sel.any():
            path = ctx.paths.pred / f"{run_id}_{s}.csv"
            pd.DataFrame({"record_id": prob_df.loc[sel, "record_id"], "predicted_label": pred[sel],
                          "confidence_score": prob_df.loc[sel, "prob"]}).to_csv(path, index=False)
            paths[f"{s}_preds"] = rel(ctx, path)
    path = ctx.paths.p6 / f"{run_id}.csv"
    pd.DataFrame({"record_id": prob_df["record_id"], "split": prob_df["split"], "model": MODEL_FAMILY,
                  "label_version": label_version, "seed": seed, "pred": pred,
                  "score": prob_df["prob"]}).to_csv(path, index=False)
    paths["p6_preds"] = rel(ctx, path)
    return paths


def run_experiment(ctx, run_id, kind, train_df, config: PhoBERTTrainConfig, seed, meta,
                   predict_test=True, save_ckpt=False):
    run_dir = ctx.paths.runs / run_id
    result_path = run_dir / "result.json"
    if result_path.exists():
        print(f"[skip] {run_id} (already finished)")
        return json.loads(result_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] {run_id}  | n_train={len(train_df):,}  lr={config.lr}  class_weight={config.class_weight}  seed={seed}")

    model, info, history = train_model(
        lambda: load_pretrained_classifier(ctx.model_config.model_name, ctx.model_config.num_labels),
        [ctx.enc[r] for r in train_df["record_id"]], train_df["label"].to_numpy(),
        [ctx.enc[r] for r in ctx.dev_ids], ctx.dev_y, config,
        seed=seed, device=ctx.device, pad_id=ctx.pad_id, amp_dtype=ctx.amp_dtype,
        num_workers=ctx.args.num_workers, tag=run_id)
    history.to_csv(run_dir / "history.csv", index=False)

    splits = EVAL_SPLITS if predict_test else ("dev",)
    prob_df = pd.concat([pd.DataFrame({"record_id": ctx.split_ids[s], "split": s,
                                       "prob": predict_probs(model, [ctx.enc[r] for r in ctx.split_ids[s]],
                                                             device=ctx.device, pad_id=ctx.pad_id,
                                                             amp_dtype=ctx.amp_dtype, batch_size=config.eval_batch_size)})
                         for s in splits], ignore_index=True)
    prob_df.to_csv(run_dir / "probs.csv", index=False)

    dev_prob = prob_df.set_index("record_id").loc[ctx.dev_ids, "prob"].to_numpy()
    threshold = find_threshold(ctx.dev_y, dev_prob, **config.threshold_grid)
    pd.DataFrame([{"threshold": t, "dev_macro_f1": binary_metrics(ctx.dev_y, dev_prob, t)["macro_f1"]}
                  for t in np.round(np.arange(0.05, 0.951, 0.01), 2)]).to_csv(run_dir / "dev_threshold_curve.csv", index=False)
    metrics, metrics050 = evaluate_probs(ctx, prob_df, threshold)

    paths = write_predictions(ctx, run_id, prob_df, threshold, meta["label_version"], seed) if predict_test else {}
    paths["model_path"] = ""
    if save_ckpt:
        out = save_checkpoint(ctx.paths.ckpt / run_id, model, tokenizer=ctx.tokenizer, dtype=torch.float16,
                              inference_config={"model_name": ctx.model_config.model_name, "max_length": ctx.max_length,
                                                "threshold": threshold, "seed": seed, "hparams": config.to_dict(),
                                                "segmenter": "VnCoreNLP RDRSegmenter",
                                                "normaliser": "ds_project.modeling.sequence.normalize_title"})
        paths["model_path"] = rel(ctx, out)

    result = {"run_id": run_id, "kind": kind, "model": MODEL_FAMILY, "model_name": ctx.model_config.model_name,
              "seed": seed, "hparams": config.to_dict(), "meta": meta, "threshold": threshold, **info,
              "max_length": ctx.max_length, "n_train": len(train_df),
              "train_clickbait_rate": float(train_df["label"].mean()),
              "metrics": metrics, "metrics_050": metrics050, "paths": paths, "gpu": ctx.gpu_name,
              "amp_dtype": str(ctx.amp_dtype), "versions": ctx.versions,
              "finished_at": datetime.datetime.now().isoformat(timespec="seconds")}
    write_json(result_path, result)
    print(f"[done] {run_id} | threshold {threshold:.2f} | dev {metrics['dev']['macro_f1']:.4f}"
          + (f" | seen {metrics['test_seen']['macro_f1']:.4f} | unseen {metrics['test_unseen']['macro_f1']:.4f}"
             if predict_test else ""))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def base_config(args, **overrides) -> PhoBERTTrainConfig:
    return PhoBERTTrainConfig(epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, **overrides)


def run_tuning(ctx) -> dict:
    args = ctx.args
    rows = []
    for lr in args.tune_lrs:
        for cw in args.tune_class_weights:
            config = base_config(args, lr=lr, class_weight=cw)
            run_id = f"tune_lr{lr:.0e}_cw{cw or 'none'}"
            r = run_experiment(ctx, run_id, "tuning", ctx.train_full, config, args.tune_seed,
                               meta={"training_cohort": "full_train_20k", "label_version": "full_corrected"},
                               predict_test=False, save_ckpt=False)
            rows.append({"config_id": run_id, "lr": lr, "class_weight": cw or "none",
                         "best_epoch": r["best_epoch"], "dev_macro_f1_050": r["metrics_050"]["dev"]["macro_f1"],
                         "optimal_threshold": r["threshold"], "dev_macro_f1": r["metrics"]["dev"]["macro_f1"],
                         "dev_accuracy": r["metrics"]["dev"]["accuracy"], "train_seconds": r["train_seconds"]})
    tuning = pd.DataFrame(rows).sort_values(["dev_macro_f1", "dev_macro_f1_050"], ascending=False)
    tuning.to_csv(ctx.paths.report / "phobert_tuning_results.csv", index=False)
    print(tuning.round(4).to_string(index=False))
    best = tuning.iloc[0]
    best_cfg = {"lr": float(best["lr"]), "class_weight": _class_weight(best["class_weight"])}
    write_best_config(ctx, best_cfg, tuned=True)
    return best_cfg


def write_best_config(ctx, cfg: dict, tuned: bool) -> None:
    final = base_config(ctx.args, **cfg)
    write_json(ctx.paths.report / "phobert_best_config.json",
               {"model_name": ctx.model_config.model_name, **final.to_dict(), "max_length": ctx.max_length,
                "tune_seed": ctx.args.tune_seed, "selection_metric": "dev macro-F1 at the dev-tuned threshold",
                "tuned": tuned})


def resolve_final_config(ctx, tuned_cfg: dict | None) -> PhoBERTTrainConfig:
    args = ctx.args
    if args.lr is not None:
        cfg, source = {"lr": args.lr, "class_weight": _class_weight(args.class_weight)}, "command line"
        write_best_config(ctx, cfg, tuned=False)
    elif tuned_cfg is not None:
        cfg, source = tuned_cfg, "tuning"
    elif (ctx.paths.report / "phobert_best_config.json").exists():
        saved = json.loads((ctx.paths.report / "phobert_best_config.json").read_text(encoding="utf-8"))
        cfg, source = {"lr": float(saved["lr"]), "class_weight": _class_weight(saved.get("class_weight"))}, "phobert_best_config.json"
    else:
        cfg, source = {"lr": 2e-5, "class_weight": None}, "fallback (no tuning found)"
        write_best_config(ctx, cfg, tuned=False)
    final = base_config(args, **cfg)
    print(f"Final hyper-parameters ({source}):", final.to_dict())
    return final


def run_full_train(ctx, config) -> list[dict]:
    tf = ctx.train_full
    n_corr = int(tf["is_corrected"].astype(str).str.lower().eq("true").sum()) if "is_corrected" in tf else None
    return [run_experiment(ctx, f"{MODEL_TAG}_full_train_s{seed}", "full_train", tf, config, seed,
                           meta={"training_cohort": "full_train_20k", "correction_level": 1.0, "subset_seed": None,
                                 "train_seed": seed, "label_version": "full_corrected", "n_corrected": n_corr},
                           save_ckpt=not ctx.args.no_checkpoints)
            for seed in ctx.args.seeds]


def run_scaling(ctx, config) -> list[dict]:
    args = ctx.args
    results = []
    for subset_seed, train_seed in zip(args.subset_seeds, args.scaling_train_seeds):
        for level in args.levels:
            run_id = f"{MODEL_TAG}_lvl{int(round(level * 100))}_s{subset_seed}"
            result_path = ctx.paths.runs / run_id / "result.json"
            if result_path.exists():
                print(f"[skip] {run_id} (already finished)")
                results.append(json.loads(result_path.read_text(encoding="utf-8")))
                continue
            df_sub = load_subset(correction_level=level, seed=subset_seed)
            assert len(df_sub) == 6400 and df_sub["label"].isin([0, 1]).all(), run_id
            results.append(run_experiment(
                ctx, run_id, "scaling", df_sub, config, train_seed,
                meta={"training_cohort": "subset_6400", "correction_level": level, "subset_seed": subset_seed,
                      "train_seed": train_seed, "label_version": f"subset_c{int(round(level * 100))}_s{subset_seed}",
                      "n_corrected": ctx.n_corrected.get((subset_seed, round(level, 2)))},
                save_ckpt=not args.no_checkpoints))
    return results


def load_results(ctx, kind):
    rows = []
    for p in sorted(ctx.paths.runs.glob("*/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["kind"] == kind and r["run_id"].startswith(MODEL_TAG):
            rows.append(r)
    return rows


def flatten(r):
    row = {"model": MODEL_FAMILY, "model_id": r["run_id"],
           "config_name": f"lr{r['hparams']['lr']:.0e}_cw{r['hparams']['class_weight'] or 'none'}",
           "training_cohort": r["meta"]["training_cohort"], "correction_level": r["meta"].get("correction_level"),
           "n_corrected": r["meta"].get("n_corrected"), "subset_seed": r["meta"].get("subset_seed"),
           "train_seed": r["seed"], "best_epoch": r["best_epoch"], "optimal_threshold": r["threshold"],
           "train_time_sec": r["train_seconds"]}
    for s in EVAL_SPLITS:
        for k in METRIC_COLS:
            row[f"{s}_{k}"] = r["metrics"][s][k]
        row[f"{s}_macro_f1_at_050"] = r["metrics_050"][s]["macro_f1"]
    row["seen_minus_unseen_macro_f1"] = row["test_seen_macro_f1"] - row["test_unseen_macro_f1"]
    row.update({"test_seen_preds": r["paths"].get("test_seen_preds"), "test_unseen_preds": r["paths"].get("test_unseen_preds"),
                "p6_preds": r["paths"].get("p6_preds"), "model_path": r["paths"].get("model_path", "")})
    return row


def scaling_summary(df):
    rows = []
    for lvl, g in df.groupby("correction_level"):
        row = {"model": MODEL_FAMILY, "correction_level": lvl, "n_corrected": g["n_corrected"].iloc[0], "n_seeds": len(g)}
        for prefix_out, prefix_in in (("", "dev_"), ("test_seen_", "test_seen_"), ("test_unseen_", "test_unseen_")):
            for k in ("macro_f1", "accuracy", "clickbait_f1", "clickbait_precision", "clickbait_recall"):
                row[f"{prefix_out}{k}_mean"] = g[f"{prefix_in}{k}"].mean()
                row[f"{prefix_out}{k}_std"] = g[f"{prefix_in}{k}"].std()
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_tables(ctx, R) -> None:
    P = ctx.paths
    R.runs_df = pd.DataFrame([flatten(r) for r in R.full_results])
    R.scaling_df = pd.DataFrame([flatten(r) for r in load_results(ctx, "scaling")])
    R.runs_df.to_csv(P.report / "phobert_runs.csv", index=False)
    R.scaling_df.to_csv(P.report / "phobert_scaling_runs.csv", index=False)

    summary_metrics = (["optimal_threshold"] + [f"{s}_{k}" for s in EVAL_SPLITS for k in METRIC_COLS[:9]]
                       + ["seen_minus_unseen_macro_f1"])
    R.summary_df = pd.DataFrame([{"metric": m, "n_seeds": R.runs_df[m].count(), "mean": R.runs_df[m].mean(),
                                  "std": R.runs_df[m].std(), "min": R.runs_df[m].min(), "max": R.runs_df[m].max()}
                                 for m in summary_metrics])
    R.summary_df["mean_plus_minus_std"] = R.summary_df.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    R.summary_df.to_csv(P.report / "phobert_summary.csv", index=False)

    R.scaling_summary_df = scaling_summary(R.scaling_df) if len(R.scaling_df) else pd.DataFrame()
    R.scaling_summary_df.to_csv(P.report / "phobert_scaling_summary.csv", index=False)

    manifest_cols = ["model_id", "model_family", "training_cohort", "correction_level", "seed", "features_dim",
                     "optimal_threshold", "dev_macro_f1", "dev_accuracy", "dev_clickbait_f1", "test_seen_macro_f1",
                     "test_seen_accuracy", "test_unseen_macro_f1", "test_unseen_accuracy", "model_path",
                     "test_seen_preds", "test_unseen_preds"]
    manifest = pd.concat([R.runs_df, R.scaling_df], ignore_index=True).assign(
        model_family=MODEL_FAMILY, features_dim=FEATURES_DIM,
        seed=lambda d: d["subset_seed"].fillna(d["train_seed"]).astype(int))[manifest_cols]
    manifest.to_csv(P.report / "phobert_manifest.csv", index=False)
    if ctx.args.update_shared_manifest:
        shared = ROOT / "data" / "manifests" / "model_manifest.csv"
        old = pd.read_csv(shared)
        pd.concat([old[~old["model_id"].isin(manifest["model_id"])], manifest], ignore_index=True).to_csv(shared, index=False)
        print("Shared manifest updated:", shared)

    p6_files = sorted(P.p6.glob(f"{MODEL_TAG}_*.csv"))
    if p6_files:
        pd.concat([pd.read_csv(f).assign(model_id=f.stem) for f in p6_files], ignore_index=True).to_csv(
            P.report / "phobert_predictions_p6_all.csv", index=False)

    show = ["model_id", "train_seed", "best_epoch", "optimal_threshold", "dev_macro_f1", "test_seen_macro_f1",
            "test_unseen_macro_f1", "test_seen_clickbait_f1", "test_unseen_clickbait_f1", "seen_minus_unseen_macro_f1"]
    print("Full train, per seed:"); print(R.runs_df[show].round(4).to_string(index=False))
    if len(R.scaling_summary_df):
        print("\nCorrection scaling (mean over correction seeds):")
        print(R.scaling_summary_df[["correction_level", "n_corrected", "n_seeds", "macro_f1_mean", "macro_f1_std",
                                    "test_seen_macro_f1_mean", "test_seen_macro_f1_std",
                                    "test_unseen_macro_f1_mean", "test_unseen_macro_f1_std"]].round(4).to_string(index=False))


def collect_other_models(ctx, R) -> None:
    P = ctx.paths
    git("fetch", "origin", "+refs/heads/*:refs/remotes/origin/*", check=False)
    _, refs = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin", check=False)
    main_preds = {p.name for p in (ROOT / "predictions").glob("*.csv")}
    for ref in [r for r in refs.split() if "/" in r and r not in ("origin/HEAD", "origin/main")]:
        code_, listing = git("ls-tree", "-r", "--name-only", ref, "--", "predictions", check=False)
        for path in listing.split():
            name = Path(path).name
            if code_ == 0 and PRED_RE.match(name) and name not in main_preds and not name.startswith(MODEL_TAG):
                dest = P.baseline / name
                if not dest.exists():
                    code2, content = git("show", f"{ref}:{path}", check=False)
                    if code2 == 0:
                        dest.write_text(content + "\n", encoding="utf-8")
                        print(f"copied {name} from {ref}")

    rows = []
    for folder in {ROOT / "predictions", P.pred, P.baseline}:
        for f in folder.glob("*.csv"):
            m = PRED_RE.match(f.name)
            if m:
                rows.append({**m.groupdict(), "path": f})
    cat = pd.DataFrame(rows).drop_duplicates(subset=["fam", "cohort", "seed", "split"])
    cat["seed"] = pd.to_numeric(cat["seed"])
    out = []
    for _, g in cat.groupby(["fam", "cohort", "split"]):
        seeded, unseeded = g[g["seed"].notna()], g[g["seed"].isna()]
        if len(unseeded) and (2026 not in set(seeded["seed"])):
            out.append(unseeded.assign(seed=2026))
        out.append(seeded)
    R.pred_cat = pd.concat(out, ignore_index=True)

    scores = []
    for _, r in R.pred_cat.iterrows():
        pr = pd.read_csv(r["path"])
        g = ctx.gold[ctx.gold["split"] == r["split"]].merge(pr, on="record_id", how="inner")
        m = binary_metrics(g["label"], g["predicted_label"], 0.5)
        scores.append({"family": r["fam"], "model": PRETTY.get(r["fam"], r["fam"]), "cohort": r["cohort"],
                       "level": None if pd.isna(r["lvl"]) else int(r["lvl"]), "seed": int(r["seed"]), "split": r["split"],
                       "n": m["n"], "macro_f1": m["macro_f1"], "clickbait_f1": m["clickbait_f1"], "path": rel(ctx, r["path"])})
    all_scores = pd.DataFrame(scores)
    all_scores.to_csv(P.report / "all_models_rescored.csv", index=False)

    cmp_ = (all_scores[all_scores["cohort"] == "full_train"]
            .groupby(["model", "split"])["macro_f1"].agg(n_seeds="count", mean="mean", std="std")
            .reset_index().pivot(index="model", columns="split"))
    cmp_.columns = [f"{s}_{k}" for k, s in cmp_.columns]
    R.compare_df = cmp_.sort_values("test_unseen_mean", ascending=False)
    R.compare_df.to_csv(P.report / "full_train_model_comparison.csv")
    print(R.compare_df.round(4).to_string())


def pred_path(R, fam, cohort, seed, split):
    c = R.pred_cat
    g = c[(c.fam == fam) & (c.cohort == cohort) & (c.split == split)]
    if seed is not None:
        g = g[g.seed == seed]
    return None if g.empty else g.sort_values("seed").iloc[0]["path"]


def bootstrap_files(ctx, path_a, path_b, split):
    a = pd.read_csv(path_a)[["record_id", "predicted_label"]]
    b = pd.read_csv(path_b)[["record_id", "predicted_label"]]
    m = (ctx.gold[ctx.gold["split"] == split][["record_id", "label"]]
         .merge(a, on="record_id").merge(b, on="record_id", suffixes=("_a", "_b")))
    return {"split": split, **paired_bootstrap(m["label"], m["predicted_label_a"], m["predicted_label_b"],
                                              n_boot=ctx.args.n_bootstrap, seed=ctx.args.bootstrap_seed)}


def run_bootstrap(ctx, R) -> None:
    rows = []
    for split in ("test_seen", "test_unseen"):
        a = pred_path(R, MODEL_TAG, "full_train", 2026, split)
        for fam in sorted(set(R.pred_cat.fam) - {MODEL_TAG}):
            b = pred_path(R, fam, "full_train", 2026, split) or pred_path(R, fam, "full_train", None, split)
            if a and b:
                rows.append({"model_a": "PhoBERT-large (s2026)", "model_b": PRETTY.get(fam, fam), **bootstrap_files(ctx, a, b, split)})
    R.boot_models = pd.DataFrame(rows)
    R.boot_models.to_csv(ctx.paths.report / "phobert_bootstrap_vs_models.csv", index=False)

    rows = []
    for s in ctx.args.subset_seeds:
        for split in ("test_seen", "test_unseen"):
            a100, a0 = pred_path(R, MODEL_TAG, "lvl100", s, split), pred_path(R, MODEL_TAG, "lvl0", s, split)
            if a100 and a0:
                rows.append({"comparison": "PhoBERT 100% vs 0%", "subset_seed": s, "level": None, **bootstrap_files(ctx, a100, a0, split)})
            for lvl in R.levels_pct:
                a, b = pred_path(R, MODEL_TAG, f"lvl{lvl}", s, split), pred_path(R, "logisticregression", f"lvl{lvl}", s, split)
                if a and b:
                    rows.append({"comparison": "PhoBERT vs LR", "subset_seed": s, "level": lvl, **bootstrap_files(ctx, a, b, split)})
    R.boot_scaling = pd.DataFrame(rows)
    R.boot_scaling.to_csv(ctx.paths.report / "phobert_bootstrap_scaling.csv", index=False)
    print(R.boot_models.round(4).to_string(index=False))


def load_preds_with_gold(ctx, run):
    rows = []
    for split in ("test_seen", "test_unseen"):
        pr = pd.read_csv(ctx.paths.root / run["paths"][f"{split}_preds"])
        rows.append(ctx.gold[ctx.gold.split == split].merge(pr, on="record_id"))
    return pd.concat(rows, ignore_index=True).assign(seed=run["seed"])


def run_breakdowns(ctx, R) -> None:
    P = ctx.paths
    full_preds = pd.concat([load_preds_with_gold(ctx, r) for r in R.full_results], ignore_index=True)

    def group_scores(by, min_n=30):
        out = []
        for keys, g in full_preds.groupby(by + ["seed"]):
            m = binary_metrics(g["label"], g["predicted_label"], 0.5)
            out.append(dict(zip(by + ["seed"], keys), n=m["n"], macro_f1=m["macro_f1"], accuracy=m["accuracy"],
                            clickbait_rate=g["label"].mean()))
        d = pd.DataFrame(out).groupby(by).agg(n=("n", "first"), clickbait_rate=("clickbait_rate", "first"),
                                              macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                                              accuracy_mean=("accuracy", "mean")).reset_index()
        return d[d["n"] >= min_n]

    R.by_source = group_scores(["split", "outlet_group", "source"]).sort_values(["split", "macro_f1_mean"])
    R.by_category = group_scores(["split", "category"]).sort_values(["split", "macro_f1_mean"])
    R.by_difficulty = group_scores(["split", "needs_adjudication"], min_n=1)
    for name, d in (("source", R.by_source), ("category", R.by_category), ("difficulty", R.by_difficulty)):
        d.to_csv(P.report / f"phobert_by_{name}.csv", index=False)

    prim = load_preds_with_gold(ctx, R.primary)
    prim["error_type"] = np.select([(prim.label == 0) & (prim.predicted_label == 1), (prim.label == 1) & (prim.predicted_label == 0)],
                                   ["false_positive", "false_negative"], "correct")
    prim["confidence_of_error"] = np.where(prim.error_type == "false_positive", prim.confidence_score, 1 - prim.confidence_score)
    errors = prim[prim.error_type != "correct"].sort_values("confidence_of_error", ascending=False)
    errors[["split", "error_type", "confidence_score", "confidence_of_error", "needs_adjudication", "source", "category",
            "title", "record_id"]].to_csv(P.report / "phobert_errors_primary.csv", index=False, encoding="utf-8-sig")
    R.error_counts = errors.groupby(["split", "error_type"]).size().unstack(fill_value=0)
    print(R.error_counts.to_string())

    rows = []
    for s in ctx.args.subset_seeds:
        for split in ("test_seen", "test_unseen"):
            p0, p100 = pred_path(R, MODEL_TAG, "lvl0", s, split), pred_path(R, MODEL_TAG, "lvl100", s, split)
            if not (p0 and p100):
                continue
            m = (ctx.gold[ctx.gold.split == split].merge(pd.read_csv(p0), on="record_id")
                 .merge(pd.read_csv(p100), on="record_id", suffixes=("_0", "_100")))
            ok0, ok100 = m.predicted_label_0 == m.label, m.predicted_label_100 == m.label
            rows.append({"subset_seed": s, "split": split, "n": len(m), "fixed_by_correction": int((~ok0 & ok100).sum()),
                         "broken_by_correction": int((ok0 & ~ok100).sum()), "both_correct": int((ok0 & ok100).sum()),
                         "both_wrong": int((~ok0 & ~ok100).sum()),
                         "fixed_clickbait": int((~ok0 & ok100 & (m.label == 1)).sum()),
                         "fixed_non_clickbait": int((~ok0 & ok100 & (m.label == 0)).sum())})
    R.correction_effect = pd.DataFrame(rows)
    R.correction_effect.to_csv(P.report / "phobert_correction_effect.csv", index=False)


def make_figures(ctx, R) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P, args = ctx.paths, ctx.args
    COL = {"phobert": "#257de0", "lr": "#f47230", "xlmr": "#00b894", "other": "#a8a8a8",
           "seen": "#6a4ce2", "unseen": "#ee7fac", "text": "#191919", "text2": "#666666", "grid": "#e8e8e8"}
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c4c4c4", "axes.labelcolor": COL["text"], "axes.titlecolor": COL["text"],
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": COL["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": COL["text2"], "ytick.color": COL["text2"], "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7,
    })

    def save_fig(fig, name, caption):
        for ext in ("png", "pdf"):
            fig.savefig(P.fig / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        R.figures[name] = caption

    fig, ax = plt.subplots(figsize=(7, 3.4))
    vals = ctx.len_df.loc[ctx.len_df.split.isin(["train", "dev"]), "n_tokens"]
    ax.hist(vals, bins=range(int(vals.min()), int(vals.max()) + 2), color=COL["phobert"], edgecolor="white", linewidth=0.6)
    ax.axvline(ctx.max_length, color=COL["text"], linewidth=1.2, linestyle="--")
    ax.text(ctx.max_length, ax.get_ylim()[1] * 0.92, f"  max_length = {ctx.max_length}", color=COL["text"], va="top")
    ax.set_xlabel("Headline length (PhoBERT tokens, incl. <s> </s>)"); ax.set_ylabel("Headlines")
    ax.set_title("Headline length after RDRSegmenter + PhoBERT BPE (train + dev)")
    pct = ctx.model_config.length_percentile
    save_fig(fig, "fig01_token_lengths",
             f"Distribution of headline length in PhoBERT tokens on train+dev; dashed line = max_length {ctx.max_length} "
             f"(p{pct:g}, truncation rate on train {ctx.length_stats.loc['train', 'truncation_rate']:.2%}).")

    if len(R.tuning_df):
        T = R.tuning_df
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        lrs = sorted(T["lr"].unique())
        for cw, style, marker in (("none", "-", "o"), ("balanced", "--", "s")):
            d = T[T["class_weight"] == cw].set_index("lr").reindex(lrs)
            if d["dev_macro_f1"].notna().any():
                ax.plot(range(len(lrs)), d["dev_macro_f1"], linestyle=style, marker=marker, color=COL["phobert"],
                        label=f"class weight: {cw}")
        b = T.iloc[0]
        ax.annotate(f"selected\n{b['dev_macro_f1']:.4f}", (lrs.index(b["lr"]), b["dev_macro_f1"]),
                    textcoords="offset points", xytext=(10, -22), fontsize=9, color=COL["text"])
        ax.set_xticks(range(len(lrs)), [f"{x:.0e}" for x in lrs])
        ax.set_xlabel("Learning rate"); ax.set_ylabel("Dev macro-F1 (tuned threshold)")
        ax.set_title(f"PhoBERT-large tuning on dev (seed {args.tune_seed})"); ax.legend(loc="lower left")
        save_fig(fig, "fig02_tuning", f"Dev macro-F1 for each learning rate × class-weight setting (one run each, seed {args.tune_seed}). "
                 "The selected configuration is used unchanged for every later run, including the correction-scaling runs.")

    full = sorted(R.full_results, key=lambda r: args.seeds.index(r["seed"]) if r["seed"] in args.seeds else 99)
    styles = ["-", "--", ":"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for r, ls in zip(full, styles):
        h = pd.read_csv(P.runs / r["run_id"] / "history.csv")
        axes[0].plot(h["epoch"], h["train_loss"], ls, color=COL["phobert"], marker="o", markersize=4, label=f"seed {r['seed']}")
        axes[1].plot(h["epoch"], h["dev_macro_f1_050"], ls, color=COL["phobert"], marker="o", markersize=4, label=f"seed {r['seed']}")
        b = h[h["is_best"]].iloc[-1]
        axes[1].plot(b["epoch"], b["dev_macro_f1_050"], marker="*", markersize=14, color=COL["phobert"],
                     markeredgecolor="white", linestyle="none")
    axes[0].set_title("Training loss (running mean per epoch)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-entropy")
    axes[1].set_title("Dev macro-F1 at threshold 0.5"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Macro-F1")
    axes[1].legend(loc="lower right"); fig.tight_layout()
    save_fig(fig, "fig03_training_curves", "Training loss and dev macro-F1 (threshold 0.5, evaluated every half epoch) "
             "for the three full-train seeds; ★ = checkpoint kept (best dev macro-F1).")

    grid = PhoBERTTrainConfig.from_dict(R.full_results[0]["hparams"]).threshold_grid
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for r, ls in zip(full, styles):
        c = pd.read_csv(P.runs / r["run_id"] / "dev_threshold_curve.csv")
        ax.plot(c["threshold"], c["dev_macro_f1"], ls, color=COL["phobert"], label=f"seed {r['seed']} (τ* = {r['threshold']:.2f})")
        ax.plot(r["threshold"], r["metrics"]["dev"]["macro_f1"], "o", color=COL["phobert"], markeredgecolor="white")
    ax.axvspan(grid["start"], grid["stop"], color="#f2f2f2", zorder=0)
    ax.set_xlabel("Decision threshold on P(clickbait)"); ax.set_ylabel("Dev macro-F1")
    ax.set_title("Threshold sensitivity on dev"); ax.legend(loc="lower center")
    save_fig(fig, "fig04_threshold_sensitivity", "Dev macro-F1 as a function of the decision threshold for the full-train seeds. "
             f"The threshold τ* is searched on dev only within the shaded range [{grid['start']}, {grid['stop']}] "
             "and then applied unchanged to both test sets.")

    primary = R.primary
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for ax, split, title in zip(axes, ("test_seen", "test_unseen"), ("Test seen (8 outlets)", "Test unseen (4 outlets)")):
        m = primary["metrics"][split]
        cmx = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        rown = cmx / cmx.sum(axis=1, keepdims=True)
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cmx[i, j]}\n({rown[i, j]:.1%})", ha="center", va="center",
                        color="white" if rown[i, j] > 0.55 else COL["text"], fontsize=11)
        ax.set_xticks([0, 1], ["non-clickbait", "clickbait"]); ax.set_yticks([0, 1], ["non-clickbait", "clickbait"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Gold"); ax.grid(False)
        ax.set_title(f"{title}\nmacro-F1 {m['macro_f1']:.4f}")
    fig.tight_layout()
    save_fig(fig, "fig05_confusion_matrices", f"Confusion matrices of PhoBERT-large (full train, seed {primary['seed']}, "
             f"threshold {primary['threshold']:.2f} from dev). Percentages are normalised by gold row.")

    metric_list = [("macro_f1", "Macro-F1"), ("clickbait_precision", "Clickbait\nprecision"), ("clickbait_recall", "Clickbait\nrecall"),
                   ("clickbait_f1", "Clickbait\nF1"), ("non_clickbait_f1", "Non-clickbait\nF1")]
    x = np.arange(len(metric_list)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for k, (split, label) in enumerate((("test_seen", "Test seen"), ("test_unseen", "Test unseen"))):
        means = [R.runs_df[f"{split}_{m}"].mean() for m, _ in metric_list]
        stds = [R.runs_df[f"{split}_{m}"].std() for m, _ in metric_list]
        pos = x + (k - 0.5) * (w + 0.02)
        ax.bar(pos, means, w, yerr=stds, capsize=3, color=COL["seen" if k == 0 else "unseen"], label=label,
               error_kw={"elinewidth": 1, "ecolor": COL["text2"]})
        for px, mv, sd in zip(pos, means, stds):
            ax.text(px, mv + (sd if sd == sd else 0) + 0.015, f"{mv:.3f}", ha="center", fontsize=8, color=COL["text"])
    ax.set_xticks(x, [l for _, l in metric_list]); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title(f"PhoBERT-large on seen vs unseen outlets (mean ± std over {len(R.runs_df)} seeds)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
    save_fig(fig, "fig06_seen_vs_unseen", "Per-class precision/recall/F1 and macro-F1 of PhoBERT-large (full train) on test seen "
             "and test unseen; bars = mean over training seeds, whiskers = std.")

    frames = []
    for f in (ROOT / "reports").rglob("*scaling*summary*.csv"):
        if "phobert" in f.name:
            continue
        d = pd.read_csv(f)
        if {"model", "correction_level", "test_seen_macro_f1_mean", "test_unseen_macro_f1_mean"} <= set(d.columns):
            frames.append(d.assign(source_file=rel(ctx, f)))
    other = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    R.lr_scaling = other[other["model"] == "LogisticRegression"] if len(other) else pd.DataFrame()
    n_corr = [ctx.n_corrected.get((args.subset_seeds[0], round(l, 2)), "?") for l in args.levels]
    xticklabels = [f"{p}%\n({n})" for p, n in zip(R.levels_pct, n_corr)]
    panels = [("", "Dev"), ("test_seen_", "Test seen"), ("test_unseen_", "Test unseen")]

    def plot_curve(ax, df, prefix, color, label, lw=2, alpha=1.0, err=True, end_label=True):
        d = df.sort_values("correction_level")
        xs, ys = d["correction_level"] * 100, d[f"{prefix}macro_f1_mean"]
        if err and f"{prefix}macro_f1_std" in d:
            ax.errorbar(xs, ys, yerr=d[f"{prefix}macro_f1_std"], color=color, marker="o", lw=lw, capsize=3, alpha=alpha,
                        label=label, markeredgecolor="white")
        else:
            ax.plot(xs, ys, color=color, marker="o", lw=lw, alpha=alpha, label=label, markersize=4)
        if end_label:
            ax.annotate(f"{label}  {ys.iloc[-1]:.3f}", (xs.iloc[-1], ys.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=COL["text"])

    S = R.scaling_summary_df
    if len(S):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
        for ax, (prefix, title) in zip(axes, panels):
            plot_curve(ax, S, prefix, COL["phobert"], "PhoBERT-large")
            if len(R.lr_scaling):
                plot_curve(ax, R.lr_scaling, prefix, COL["lr"], "Logistic Regression")
            ax.set_xticks(R.levels_pct, xticklabels); ax.set_xlim(-8, 135)
            ax.set_title(title); ax.set_xlabel("Disagreements corrected (labels changed)")
        axes[0].set_ylabel("Macro-F1 (mean ± std, 3 seeds)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
        fig.tight_layout()
        save_fig(fig, "fig07_correction_scaling_phobert_vs_lr",
                 "Correction-scaling ablation on the fixed 6,400-record train subset: macro-F1 versus the share of LLM–human "
                 "disagreements replaced by human gold (number of labels changed in brackets). Points = mean over 3 correction "
                 "seeds, whiskers = std. Hyper-parameters fixed across levels; checkpoint and threshold chosen on dev.")

        if len(other):
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
            for ax, (prefix, title) in zip(axes, panels):
                ends = []
                for name, g in other.groupby("model"):
                    if name != "LogisticRegression" and f"{prefix}macro_f1_mean" in g:
                        plot_curve(ax, g, prefix, COL["other"], name, lw=1.2, err=False, end_label=False)
                        ends.append([g.sort_values("correction_level").iloc[-1][f"{prefix}macro_f1_mean"], name])
                if ends:
                    ends.sort()
                    lo, hi = ax.get_ylim(); gap = (hi - lo) * 0.055
                    for k in range(1, len(ends)):
                        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
                    for y, name in ends:
                        ax.annotate(name, (100, y), xytext=(8, 0), textcoords="offset points", va="center",
                                    fontsize=7.5, color=COL["text2"], annotation_clip=False)
                if len(R.lr_scaling):
                    plot_curve(ax, R.lr_scaling, prefix, COL["lr"], "Logistic Regression", err=False, end_label=False)
                plot_curve(ax, S, prefix, COL["phobert"], "PhoBERT-large", err=False, end_label=False)
                ax.set_xticks(R.levels_pct, [f"{p}%" for p in R.levels_pct]); ax.set_xlim(-8, 140)
                ax.set_title(title); ax.set_xlabel("Disagreements corrected")
            axes[0].set_ylabel("Macro-F1 (mean of 3 seeds)")
            h, l = axes[0].get_legend_handles_labels()
            keep = [i for i, v in enumerate(l) if v in ("PhoBERT-large", "Logistic Regression")]
            fig.legend([h[i] for i in keep] + [plt.Line2D([], [], color=COL["other"], lw=1.2)],
                       [l[i] for i in keep] + ["other models (labelled)"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
            fig.tight_layout()
            save_fig(fig, "fig08_correction_scaling_all_models",
                     "Correction-scaling curves of all models with scaling results in the repository (grey), with PhoBERT-large "
                     "and Logistic Regression highlighted.")

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, (prefix, title) in zip(axes, panels[1:]):
            d = S.sort_values("correction_level")
            for key, ls, mk, lab in (("clickbait_precision", "-", "o", "precision"), ("clickbait_recall", "--", "s", "recall"),
                                     ("clickbait_f1", ":", "^", "F1")):
                ax.errorbar(d["correction_level"] * 100, d[f"{prefix}{key}_mean"], yerr=d[f"{prefix}{key}_std"], linestyle=ls,
                            marker=mk, color=COL["phobert"], capsize=3, label=f"clickbait {lab}", markeredgecolor="white")
            ax.set_xticks(R.levels_pct, [f"{p}%" for p in R.levels_pct]); ax.set_title(title); ax.set_xlabel("Disagreements corrected")
        axes[0].set_ylabel("Score (clickbait class)"); axes[1].legend(loc="lower right")
        fig.tight_layout()
        save_fig(fig, "fig09_scaling_precision_recall",
                 "Clickbait-class precision, recall and F1 of PhoBERT-large across correction levels (mean ± std, 3 seeds).")

    if len(R.compare_df):
        d = R.compare_df.sort_values("test_unseen_mean")
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(d) + 1.6), sharey=True)
        for ax, split, title in zip(axes, ("test_seen", "test_unseen"), ("Test seen", "Test unseen")):
            for i, (name, r) in enumerate(d.iterrows()):
                color = (COL["phobert"] if name == "PhoBERT-large" else COL["lr"] if name == "Logistic Regression"
                         else COL["xlmr"] if name == "XLM-R-large" else COL["other"])
                std = r.get(f"{split}_std")
                ax.errorbar(r[f"{split}_mean"], i, xerr=0 if pd.isna(std) else std, fmt="o", color=color, capsize=3,
                            markersize=8, markeredgecolor="white")
                seeds = int(r[f"{split}_n_seeds"])
                x_end = r[f"{split}_mean"] + (0 if pd.isna(std) else std)
                ax.annotate(f"{r[f'{split}_mean']:.3f}" + (f" ± {std:.3f}" if seeds > 1 else ""), (x_end, i),
                            xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=COL["text"])
            ax.set_title(title); ax.set_xlabel("Macro-F1"); ax.grid(axis="y", visible=False)
            lo = d[f"{split}_mean"].min()
            ax.set_xlim(lo - 0.03, (d[f"{split}_mean"] + d[f"{split}_std"].fillna(0)).max() + 0.07)
        axes[0].set_yticks(range(len(d)), [f"{m}  (n={int(d.loc[m, 'test_seen_n_seeds'])})" for m in d.index])
        fig.tight_layout()
        save_fig(fig, "fig10_model_comparison_full_train",
                 "Macro-F1 of every model trained on the full corrected train set, re-computed from each model's prediction "
                 "file against the same gold labels; ± = std over training seeds where several seeds exist (n = number of seeds).")

    B = R.boot_models
    if len(B):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.45 * B["model_b"].nunique() + 1.6), sharey=True)
        order = (B[B.split == "test_unseen"].sort_values("delta_macro_f1")["model_b"].tolist() or B["model_b"].unique().tolist())
        for ax, split, title in zip(axes, ("test_seen", "test_unseen"), ("Test seen", "Test unseen")):
            d = B[B.split == split].set_index("model_b").reindex(order)
            for i, (name, r) in enumerate(d.iterrows()):
                if pd.isna(r["delta_macro_f1"]):
                    continue
                color = COL["phobert"] if r["significant_95"] else COL["other"]
                ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=color, lw=2)
                ax.plot(r["delta_macro_f1"], i, "o", color=color, markersize=8, markeredgecolor="white")
                ax.annotate(f"{r['delta_macro_f1']:+.3f}", (max(r["ci_high"], 0), i), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=COL["text"])
            ax.axvline(0, color=COL["text2"], lw=1)
            ax.set_title(title); ax.set_xlabel("Δ macro-F1 (PhoBERT − model), 95% CI"); ax.grid(axis="y", visible=False)
        axes[0].set_yticks(range(len(order)), order)
        fig.tight_layout()
        save_fig(fig, "fig11_bootstrap_vs_models", f"Paired bootstrap ({args.n_bootstrap} resamples of the same gold records) of the "
                 "macro-F1 difference between PhoBERT-large (full train, seed 2026) and each other full-train model. "
                 "Blue = 95% CI excludes 0; grey = not significant.")

    d = R.by_source.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(d) + 1.2))
    colors = [COL["seen"] if s == "test_seen" else COL["unseen"] for s in d["split"]]
    ax.barh(range(len(d)), d["macro_f1_mean"], xerr=d["macro_f1_std"], color=colors, height=0.62, capsize=3,
            error_kw={"elinewidth": 1, "ecolor": COL["text2"]})
    for i, r in d.iterrows():
        ax.text(r["macro_f1_mean"] + (0 if pd.isna(r["macro_f1_std"]) else r["macro_f1_std"]) + 0.015, i,
                f"{r['macro_f1_mean']:.3f}  (n={r['n']}, {r['clickbait_rate']:.0%} cb)", va="center", fontsize=8.5, color=COL["text"])
    ax.set_yticks(range(len(d)), d["source"]); ax.set_xlim(0, 1.25); ax.set_xlabel("Macro-F1 (mean ± std over seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL["seen"]), plt.Rectangle((0, 0), 1, 1, color=COL["unseen"])],
              labels=["seen outlet (test seen)", "unseen outlet (test unseen)"], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("PhoBERT-large macro-F1 by outlet")
    save_fig(fig, "fig12_by_outlet", "PhoBERT-large (full train) macro-F1 per outlet; n = gold test records, cb = share of "
             "clickbait in gold. Outlets with fewer than 30 test records are omitted.")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for k, (flag, label, color) in enumerate(((False, "annotators agreed", COL["other"]), (True, "needed adjudication", COL["phobert"]))):
        d = R.by_difficulty[R.by_difficulty["needs_adjudication"] == flag].set_index("split").reindex(["test_seen", "test_unseen"])
        pos = np.arange(2) + (k - 0.5) * 0.4
        ax.bar(pos, d["accuracy_mean"], 0.38, color=color, label=label)
        for px, (acc, n) in zip(pos, zip(d["accuracy_mean"], d["n"])):
            if not pd.isna(acc):
                ax.text(px, acc + 0.02, f"{acc:.2f}\n(n={int(n)})", ha="center", fontsize=8.5, color=COL["text"])
    ax.set_xticks([0, 1], ["Test seen", "Test unseen"]); ax.set_ylim(0, 1.15); ax.set_ylabel("Accuracy (mean over seeds)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1)); ax.set_title("Errors concentrate on hard (adjudicated) headlines?")
    save_fig(fig, "fig13_by_annotation_difficulty", "PhoBERT-large accuracy on gold records where the two human annotators "
             "agreed vs records that needed adjudication (disagreement or a borderline flag).")


def write_report_md(ctx, R) -> None:
    P, args = ctx.paths, ctx.args
    hp = R.full_results[0]["hparams"]

    def fmt_pm(metric):
        r = R.summary_df.set_index("metric").loc[metric]
        return f"{r['mean']:.4f} ± {r['std']:.4f}"

    ls = ctx.length_stats
    lines = [f"# {MODEL_FAMILY}: results (P8)", "",
             f"_Generated {datetime.datetime.now():%Y-%m-%d %H:%M} on {ctx.gpu_name}; all selection on dev only. Versions: {ctx.versions}._", "",
             "## 1. Setup", "",
             f"- Pre-trained model: `{ctx.model_config.model_name}` (PhoBERT, Nguyen & Nguyen 2020), {FEATURES_DIM}-d hidden size, classification head on `<s>`.",
             "- Input: headline only. Preprocessing: `normalize_title` (NFC, tone normalisation; case/punctuation kept) → VnCoreNLP RDRSegmenter word segmentation → PhoBERT BPE.",
             f"- max_length = {ctx.max_length} (p{ctx.model_config.length_percentile:g} of train+dev); truncation: "
             + ", ".join(f"{s} {ls.loc[s, 'truncation_rate']:.2%}" for s in ls.index) + ".",
             f"- Optimiser AdamW (weight decay {hp['weight_decay']}), cosine schedule, warm-up {hp['warmup_ratio']:.0%}, "
             f"{hp['epochs']} epochs, batch {hp['batch_size']}, grad-clip {hp['max_grad_norm']}, mixed precision ({R.full_results[0]['amp_dtype']}).",
             f"- Selected: lr = {hp['lr']:g}, class weight = {hp['class_weight'] or 'none'}. "
             f"Checkpoint = best dev macro-F1 (evaluated every {hp['eval_interval_epochs']} epoch); "
             f"threshold searched on dev in [{hp.get('threshold_start', 0.25)}, {hp.get('threshold_stop', 0.75)}].",
             f"- Seeds: full train {args.seeds}; scaling correction seeds {args.subset_seeds} with training seeds {args.scaling_train_seeds}.", ""]
    if len(R.tuning_df):
        lines += ["## 2. Tuning on dev", "", md_table(R.tuning_df.drop(columns=["config_id"])), ""]
    lines += ["## 3. Full train (20,000 records), per seed", "",
              md_table(R.runs_df[["model_id", "train_seed", "best_epoch", "optimal_threshold", "dev_macro_f1", "test_seen_macro_f1",
                                  "test_seen_clickbait_f1", "test_unseen_macro_f1", "test_unseen_clickbait_f1", "seen_minus_unseen_macro_f1"]]), "",
              "**Mean ± std over seeds**", "",
              f"- Dev macro-F1: {fmt_pm('dev_macro_f1')}",
              f"- Test seen macro-F1: {fmt_pm('test_seen_macro_f1')} (clickbait F1 {fmt_pm('test_seen_clickbait_f1')})",
              f"- Test unseen macro-F1: {fmt_pm('test_unseen_macro_f1')} (clickbait F1 {fmt_pm('test_unseen_clickbait_f1')})",
              f"- Seen − unseen gap: {fmt_pm('seen_minus_unseen_macro_f1')}", ""]
    if len(R.compare_df):
        lines += ["## 4. Comparison with the other full-train models (re-scored from prediction files)", "",
                  md_table(R.compare_df.reset_index()), ""]
    if len(R.boot_models):
        lines += ["### Paired bootstrap, PhoBERT − model", "",
                  md_table(R.boot_models[["split", "model_b", "n_common", "macro_f1_a", "macro_f1_b", "delta_macro_f1",
                                          "ci_low", "ci_high", "significant_95"]]), ""]
    if len(R.scaling_summary_df):
        lines += ["## 5. Correction scaling on the 6,400 subset (mean ± std over 3 correction seeds)", "",
                  md_table(R.scaling_summary_df[["correction_level", "n_corrected", "n_seeds", "macro_f1_mean", "macro_f1_std",
                                                 "test_seen_macro_f1_mean", "test_seen_macro_f1_std",
                                                 "test_unseen_macro_f1_mean", "test_unseen_macro_f1_std"]]), ""]
        if len(R.lr_scaling):
            lines += ["Logistic Regression (P3), same levels:", "",
                      md_table(R.lr_scaling[["correction_level", "macro_f1_mean", "test_seen_macro_f1_mean", "test_unseen_macro_f1_mean"]]), ""]
        if len(R.boot_scaling):
            lines += ["### Paired bootstrap, scaling", "", md_table(R.boot_scaling.drop(columns=["significant_95"]).round(4)), ""]
        if len(R.correction_effect):
            lines += ["### Test records fixed / broken by going from 0% to 100% correction", "", md_table(R.correction_effect), ""]
    lines += ["## 6. Breakdowns", "", "### By outlet", "", md_table(R.by_source), "", "### By annotation difficulty", "",
              md_table(R.by_difficulty), "", "### Error counts (primary run)", "", md_table(R.error_counts.reset_index()), "",
              "Most confident errors: `reports/phobert/phobert_errors_primary.csv`.", "", "## 7. Figures", ""]
    lines += [f"- **{name}** (`reports/figures/phobert/{name}.png`): {cap}" for name, cap in R.figures.items()]
    (P.report / "phobert_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Written:", P.report / "phobert_report.md")


def run_report(ctx) -> None:
    R = SimpleNamespace(figures={}, levels_pct=[int(round(l * 100)) for l in ctx.args.levels])
    R.full_results = sorted(load_results(ctx, "full_train"), key=lambda r: r["seed"])
    if not R.full_results:
        print("No finished full-train runs; run --mode train first.")
        return
    R.primary = next((r for r in R.full_results if r["seed"] == 2026), R.full_results[0])
    tuning_csv = ctx.paths.report / "phobert_tuning_results.csv"
    R.tuning_df = pd.read_csv(tuning_csv) if tuning_csv.exists() else pd.DataFrame()

    aggregate_tables(ctx, R)
    collect_other_models(ctx, R)
    run_bootstrap(ctx, R)
    run_breakdowns(ctx, R)
    if not ctx.args.skip_figures:
        make_figures(ctx, R)
    R.lr_scaling = getattr(R, "lr_scaling", pd.DataFrame())
    write_report_md(ctx, R)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune, train and evaluate PhoBERT-large (P8).")
    parser.add_argument("--mode", choices=["all", "tune", "train", "scaling", "report"], default="all")
    parser.add_argument("--skip-tuning", action="store_true", help="In --mode all, do not run the tuning stage.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-root", type=Path, default=ROOT, help="Folder that receives predictions/, reports/, models/.")
    parser.add_argument("--vncorenlp-dir", type=Path, default=ROOT / "vncorenlp",
                        help="Where VnCoreNLP is downloaded (use a path without spaces for Java).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None, help="Fix the learning rate (skips the saved/tuned config).")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none", help="Used together with --lr.")
    parser.add_argument("--tune-lrs", type=str, default="1e-5,2e-5,3e-5")
    parser.add_argument("--tune-class-weights", type=str, default="none,balanced")
    parser.add_argument("--tune-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=str, default="2026,42,123", help="Full-train training seeds.")
    parser.add_argument("--subset-seeds", type=str, default="2026,42,123", help="Correction (subset) seeds.")
    parser.add_argument("--scaling-train-seeds", type=str, default="101,202,303",
                        help="Training seed paired with each subset seed (same order).")
    parser.add_argument("--levels", type=str, default="0.0,0.25,0.5,0.75,1.0")
    parser.add_argument("--no-checkpoints", action="store_true", help="Do not save full-train / scaling checkpoints.")
    parser.add_argument("--update-shared-manifest", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    args.seeds = _csv_list(args.seeds, int)
    args.subset_seeds = _csv_list(args.subset_seeds, int)
    args.scaling_train_seeds = _csv_list(args.scaling_train_seeds, int)
    if len(args.scaling_train_seeds) != len(args.subset_seeds):
        parser.error("--scaling-train-seeds must have one seed per --subset-seeds entry")
    args.levels = _csv_list(args.levels, float)
    args.tune_lrs = _csv_list(args.tune_lrs, float)
    args.tune_class_weights = [_class_weight(v) for v in _csv_list(args.tune_class_weights, str)]
    return args


def main() -> None:
    args = parse_args()
    ctx = build_context(args)

    tuned_cfg = None
    if args.mode == "tune" or (args.mode == "all" and not args.skip_tuning and args.lr is None):
        tuned_cfg = run_tuning(ctx)
    if args.mode in ("all", "train", "scaling"):
        final = resolve_final_config(ctx, tuned_cfg)
        if args.mode in ("all", "train"):
            run_full_train(ctx, final)
        if args.mode in ("all", "scaling"):
            run_scaling(ctx, final)
    if args.mode in ("all", "report"):
        run_report(ctx)


if __name__ == "__main__":
    main()
