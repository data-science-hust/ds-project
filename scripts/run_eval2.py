"""EVAL2: score every saved test prediction against the human gold labels.

Reads predictions/*.csv (one file per model x training cohort x seed x test split),
joins them with data/annotations/human/gold/test_gold_{seen,unseen}.csv and writes
reports/eval2/:

  runs.csv            every prediction file with the full metric set
  main.csv            models trained on the full corrected 20k set, mean +- sd over seeds,
                      with a 95% bootstrap CI of the seed-averaged macro-F1
  paired_bootstrap.csv  pairwise macro-F1 differences between full-train models (paired bootstrap)
  by_outlet.csv       per-outlet accuracy, clickbait recall and predicted vs true clickbait rate
  by_annotator_agreement.csv  error rate on headlines the two annotators agreed on vs disputed
  scaling.csv         correction-scaling ablation, mean +- sd over seeds per model and level
  errors_<model>.csv  false positives / negatives of the best model with headline text
  result.md           readable summary

TextCNN's correction levels come from the subset rerun (predictions/textcnn_subset_rerun_20261221_1018/,
trained on the 6,400-record subset like the other models). Only its seed-123 predictions were kept, so its
scaling macro-F1 is replaced by the three-seed mean from that run's report; its other scaling metrics are seed 123.

Usage: python scripts/run_eval2.py [--n-boot 2000] [--seed 2026]
"""

from __future__ import annotations

import argparse
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "predictions"
GOLD_DIR = ROOT / "data" / "annotations" / "human" / "gold"
OUT = ROOT / "reports" / "eval2"

PRETTY = {
    "logisticregression": "Logistic Regression", "linearsvm": "Linear SVM", "randomforest": "Random Forest",
    "xgboost": "XGBoost", "bilstm": "BiLSTM", "bigru": "BiGRU", "textcnn": "TextCNN",
    "phobertlarge": "PhoBERT-large", "xlmrlarge": "XLM-R-large",
}
UNSEEDED = {"xlmrlarge": 2026}  # xlmrlarge_full_train_test_*.csv is its seed-2026 run (no _s2026 file)
ORDER = list(PRETTY)
FAMILY = {k: ("classical" if k in ORDER[:4] else "neural") for k in ORDER}
MARGIN_MODELS = {"linearsvm"}  # score is an SVM margin, not a probability: no Brier score
# bigru_scratch_full_train_* = BiGRU with embeddings learned from scratch
PRED_RE = re.compile(r"^(?P<fam>[a-z]+?)(?P<tag>_scratch)?_(?P<cohort>full_train|lvl(?P<lvl>\d+))(?:_s(?P<seed>\d+))?"
                     r"_(?P<split>test_seen|test_unseen)\.csv$")
SPLITS = {"test_seen": "seen outlets", "test_unseen": "unseen outlets"}
TEXTCNN_RERUN = "textcnn_subset_rerun_20261221_1018"  # TextCNN scaling on the 6,400-record subset


# ----------------------------------------------------------------------------- metrics
def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None, margin: bool) -> dict:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": len(y), "true_cb_rate": y.mean(), "pred_cb_rate": pred.mean(),
        "accuracy": (pred == y).mean(), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": p.mean(), "macro_recall": r.mean(), "macro_f1": f.mean(),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "cb_precision": p[1], "cb_recall": r[1], "cb_f1": f[1],
        "non_precision": p[0], "non_recall": r[0], "non_f1": f[0],
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "mcc": matthews_corrcoef(y, pred), "kappa": cohen_kappa_score(y, pred),
        "roc_auc": np.nan, "pr_auc": np.nan, "brier": np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    if score is not None and not np.isnan(score).any():
        out["roc_auc"] = roc_auc_score(y, score)
        out["pr_auc"] = average_precision_score(y, score)
        if not margin:
            out["brier"] = brier_score_loss(y, np.clip(score, 0, 1))
    return out


def macro_f1_boot(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Macro-F1 for each bootstrap resample (rows of idx), vectorised."""
    yy, pp = y[idx], pred[idx]
    tp = ((yy == 1) & (pp == 1)).sum(1)
    tn = ((yy == 0) & (pp == 0)).sum(1)
    fp = ((yy == 0) & (pp == 1)).sum(1)
    fn = ((yy == 1) & (pp == 0)).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
        f0 = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
    return (f0 + f1) / 2


# ----------------------------------------------------------------------------- loading
def load_gold() -> dict[str, pd.Series]:
    gold = {}
    for split, name in [("test_seen", "test_gold_seen.csv"), ("test_unseen", "test_gold_unseen.csv")]:
        g = pd.read_csv(GOLD_DIR / name, encoding="utf-8-sig").dropna(subset=["final_label"])
        gold[split] = g.set_index("record_id")["final_label"].astype(int)
    return gold


def load_predictions() -> pd.DataFrame:
    rows = []
    rerun = PRED_DIR / TEXTCNN_RERUN
    paths = sorted(PRED_DIR.glob("*.csv")) + sorted(rerun.glob("*.csv"))
    for path in paths:
        m = PRED_RE.match(path.name)
        if not m:
            print(f"skip (name): {path.name}")
            continue
        fam, cohort, seed, split = m["fam"], m["cohort"], m["seed"], m["split"]
        # the older TextCNN levels re-labelled the subset inside the full 20k set; use the subset rerun instead
        if fam == "textcnn" and cohort != "full_train" and path.parent != rerun and rerun.exists():
            continue
        # an unseeded copy (e.g. bilstm_full_train_test_*.csv) duplicates one seeded run; keep the seeded files only
        prefix = f"{fam}{m['tag'] or ''}_{cohort}"
        if seed is None and fam not in UNSEEDED and any(path.parent.glob(f"{prefix}_s*_{split}.csv")):
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        score_col = "confidence_score" if "confidence_score" in df else "probability"
        rows.append(pd.DataFrame({
            "family": fam, "cohort": cohort,
            "level": 100 if cohort == "full_train" else int(m["lvl"]),
            "seed": int(seed) if seed else (123 if path.parent == rerun else UNSEEDED.get(fam, -1)), "split": split,
            "record_id": df["record_id"], "pred": df["predicted_label"].astype(int),
            "score": df[score_col].astype(float),
        }))
    return pd.concat(rows, ignore_index=True)


def load_meta() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", encoding="utf-8-sig",
                    usecols=["record_id", "split", "source", "category", "title", "sapo"])
    return d[d.split.isin(SPLITS)].set_index("record_id")


# ----------------------------------------------------------------------------- analyses
def run_table(preds: pd.DataFrame, gold: dict) -> pd.DataFrame:
    rows = []
    for (fam, cohort, level, seed, split), g in preds.groupby(["family", "cohort", "level", "seed", "split"]):
        g = g[g.record_id.isin(gold[split].index)]
        y = gold[split].loc[g.record_id].to_numpy()
        rows.append({"family": fam, "model": PRETTY[fam], "cohort": cohort, "level": level, "seed": seed,
                     "split": split, **metrics(y, g.pred.to_numpy(), g.score.to_numpy(), fam in MARGIN_MODELS)})
    return pd.DataFrame(rows)


def dev_scores() -> tuple[dict, pd.DataFrame]:
    """Development macro-F1 per full-train model (seed mean) and per scaling run, from the training reports."""
    import json
    rep = ROOT / "reports"
    full = {}
    hp = json.loads((rep / "ml" / "best_hyperparameters.json").read_text(encoding="utf-8"))
    for key, fam in [("LogisticRegression", "logisticregression"), ("LinearSVM", "linearsvm"),
                     ("RandomForest", "randomforest"), ("XGBoost", "xgboost")]:
        full[fam] = hp[key]["metrics"]["macro_f1"]
    for fam, f in [("bilstm", "bilstm_runs"), ("bigru", "bigru_runs"), ("phobertlarge", "phobert_runs")]:
        full[fam] = pd.read_csv(rep / "dl" / f"{f}.csv").dev_macro_f1.mean()
    full["xlmrlarge"] = pd.read_csv(rep / "xlmr" / "xlmr_runs.csv").dev_macro_f1.mean()
    tc = pd.read_csv(rep / "dl" / "textcnn_runs.csv")
    full["textcnn"] = tc[(tc.correction_level == 1.0) & (tc.seed == 123)].dev_macro_f1.iloc[0]  # the saved run
    # scaling runs: dev macro-F1 per (family, level, seed), used to flag diverged fine-tuning runs
    ph = pd.read_csv(rep / "dl" / "phobert_scaling_runs.csv")
    scal = pd.DataFrame({"family": "phobertlarge", "level": (ph.correction_level * 100).round().astype(int),
                         "seed": ph.subset_seed.astype(int), "dev_macro_f1": ph.dev_macro_f1})
    bg = pd.read_csv(rep / "dl" / "bigru_scaling_runs.csv")  # its macro_f1 column is the dev score
    scal = pd.concat([scal, pd.DataFrame({"family": "bigru", "level": bg.correction_level_percent.astype(int),
                                          "seed": bg.seed.astype(int), "dev_macro_f1": bg.macro_f1})], ignore_index=True)
    return full, scal


def seed_matrix(preds: pd.DataFrame, gold: dict, fam: str, cohort: str, split: str):
    """Gold vector and a (seeds x n) prediction matrix aligned on the gold record order."""
    g = preds[(preds.family == fam) & (preds.cohort == cohort) & (preds.split == split)]
    ids = gold[split].index[gold[split].index.isin(g.record_id)]
    mat = np.stack([s.set_index("record_id").loc[ids, "pred"].to_numpy() for _, s in g.groupby("seed")])
    return gold[split].loc[ids].to_numpy(), mat, ids


def main_table(runs: pd.DataFrame, preds: pd.DataFrame, gold: dict, idx_cache: dict) -> pd.DataFrame:
    full = runs[runs.cohort == "full_train"]
    keys = [c for c in full.columns if c not in ("family", "model", "cohort", "level", "seed", "split")]
    rows = []
    for (fam, split), g in full.groupby(["family", "split"], sort=False):
        row = {"family": fam, "model": PRETTY[fam], "split": split, "n_seeds": len(g)}
        for k in keys:
            row[k] = g[k].mean()
            row[f"{k}_sd"] = g[k].std(ddof=1) if len(g) > 1 else np.nan
        if fam in preds.family.unique():
            y, mat, _ = seed_matrix(preds, gold, fam, "full_train", split)
            boot = np.mean([macro_f1_boot(y, p, idx_cache[split]) for p in mat], axis=0)
            row["macro_f1_lo"], row["macro_f1_hi"] = np.percentile(boot, [2.5, 97.5])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["order"] = out.family.map(ORDER.index)
    return out.sort_values(["split", "order"]).drop(columns="order")


def paired(preds: pd.DataFrame, gold: dict, idx_cache: dict) -> pd.DataFrame:
    fams = [f for f in ORDER if f in preds[preds.cohort == "full_train"].family.unique()]
    rows = []
    for split in SPLITS:
        boots, point = {}, {}
        for f in fams:
            y, mat, _ = seed_matrix(preds, gold, f, "full_train", split)
            boots[f] = np.mean([macro_f1_boot(y, p, idx_cache[split]) for p in mat], axis=0)
            point[f] = np.mean([f1_score(y, p, average="macro") for p in mat])
        for a, b in combinations(fams, 2):
            d = boots[a] - boots[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"split": split, "model_a": PRETTY[a], "model_b": PRETTY[b],
                         "diff": point[a] - point[b], "ci_lo": lo, "ci_hi": hi,
                         "p_two_sided": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())),
                         "significant": not (lo <= 0 <= hi)})
    return pd.DataFrame(rows)


def by_outlet(preds: pd.DataFrame, gold: dict, meta: pd.DataFrame) -> pd.DataFrame:
    full = preds[preds.cohort == "full_train"].copy()
    full["y"] = [gold[s].get(r, np.nan) for s, r in zip(full.split, full.record_id)]
    full = full.dropna(subset=["y"])
    full["source"] = meta.loc[full.record_id, "source"].to_numpy()
    rows = []
    for (fam, split, src, seed), g in full.groupby(["family", "split", "source", "seed"]):
        y, p = g.y.to_numpy().astype(int), g.pred.to_numpy()
        rows.append({"family": fam, "model": PRETTY[fam], "split": split, "source": src, "seed": seed,
                     "n": len(y), "true_cb_rate": y.mean(), "pred_cb_rate": p.mean(),
                     "accuracy": (y == p).mean(), "macro_f1": f1_score(y, p, average="macro", zero_division=0),
                     "cb_recall": p[y == 1].mean() if (y == 1).any() else np.nan,
                     "non_recall": 1 - p[y == 0].mean() if (y == 0).any() else np.nan})
    df = pd.DataFrame(rows)
    return df.groupby(["family", "model", "split", "source"], as_index=False).mean(numeric_only=True).drop(columns="seed")


def by_agreement(preds: pd.DataFrame) -> pd.DataFrame:
    """Error rate and macro-F1 on headlines where the two annotators agreed vs disagreed (adjudicated)."""
    rows = []
    for split, name in [("test_seen", "test_gold_seen.csv"), ("test_unseen", "test_gold_unseen.csv")]:
        g = pd.read_csv(GOLD_DIR / name, encoding="utf-8-sig").dropna(subset=["final_label"])
        disputed = g.set_index("record_id")["needs_adjudication"].astype(str).str.lower().eq("true")
        y_all = g.set_index("record_id")["final_label"].astype(int)
        full = preds[(preds.cohort == "full_train") & (preds.split == split)]
        for (fam, seed), s in full.groupby(["family", "seed"]):
            s = s[s.record_id.isin(y_all.index)]
            y, p, d = y_all.loc[s.record_id].to_numpy(), s.pred.to_numpy(), disputed.loc[s.record_id].to_numpy()
            for flag, label in [(False, "agreed"), (True, "disputed")]:
                m = d == flag
                rows.append({"family": fam, "model": PRETTY[fam], "split": split, "seed": seed, "annotators": label,
                             "n": int(m.sum()), "error_rate": (y[m] != p[m]).mean(),
                             "macro_f1": f1_score(y[m], p[m], average="macro")})
    df = pd.DataFrame(rows)
    return df.groupby(["family", "model", "split", "annotators"], as_index=False).mean(numeric_only=True).drop(columns="seed")


def scaling(runs: pd.DataFrame) -> pd.DataFrame:
    lv = runs[runs.cohort != "full_train"]
    agg = lv.groupby(["family", "model", "split", "level"]).agg(
        n_seeds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        cb_f1=("cb_f1", "mean"), mcc=("mcc", "mean"), roc_auc=("roc_auc", "mean")).reset_index()
    # TextCNN kept only its seed-123 predictions: take its macro-F1 mean/sd over the three seeds from the run report
    tc_path = ROOT / "reports" / "dl" / TEXTCNN_RERUN / "textcnn_scaling_runs.csv"
    agg["design"] = "subset 6,400 only"
    if tc_path.exists():
        tc = pd.read_csv(tc_path)
        tc["level"] = (tc.correction_level * 100).round().astype(int)
        for split in SPLITS:
            st = tc.groupby("level")[f"{split}_macro_f1"].agg(["mean", "std", "size"])
            for lvl, r in st.iterrows():
                m = (agg.family == "textcnn") & (agg.split == split) & (agg.level == lvl)
                agg.loc[m, ["macro_f1", "macro_f1_sd", "n_seeds"]] = [r["mean"], r["std"], r["size"]]
        agg.loc[agg.family == "textcnn", "design"] = "subset 6,400 only (macro-F1: 3 seeds; other metrics: seed 123)"
    return agg


def errors(preds: pd.DataFrame, gold: dict, meta: pd.DataFrame, fam: str) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        y, mat, ids = seed_matrix(preds, gold, fam, "full_train", split)
        vote = (mat.mean(0) >= 0.5).astype(int)  # majority over seeds
        wrong = vote != y
        d = meta.loc[ids[wrong], ["source", "category", "title"]].copy()
        d.insert(0, "split", split)
        d["gold"] = y[wrong]
        d["error"] = np.where(d.gold == 1, "FN", "FP")
        d["seed_agreement"] = np.where(d.gold == 1, 1 - mat.mean(0)[wrong], mat.mean(0)[wrong])
        rows.append(d.reset_index())
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- report
def fmt(v, sd=None, d=3):
    if pd.isna(v):
        return "–"
    return f"{v:.{d}f}" if sd is None or pd.isna(sd) else f"{v:.{d}f} ± {sd:.{d}f}"


def write_md(main: pd.DataFrame, pair: pd.DataFrame, outlet: pd.DataFrame, scal: pd.DataFrame,
             best: str, err: pd.DataFrame) -> str:
    L = ["# EVAL2 – classifiers on the seen-outlet (test_seen) and unseen-outlet (test_unseen) test sets", "",
         "Generated by `scripts/run_eval2.py`. Mean ± sd over training seeds; CI = 95% bootstrap interval of the",
         "seed-averaged macro-F1 (2,000 resamples). TextCNN scaling: subset rerun, macro-F1 over 3 seeds.",
         ""]
    cols = ["macro_f1", "accuracy", "balanced_accuracy", "mcc", "cb_precision", "cb_recall", "cb_f1", "roc_auc", "pr_auc", "brier"]
    for split, name in SPLITS.items():
        L += [f"## Full-train models – {name} ({split})", "",
              "| Model | seeds | Dev Macro-F1 | Macro-F1 | 95% CI | Acc | Bal. acc | MCC | CB-P | CB-R | CB-F1 | ROC-AUC | PR-AUC | Brier | pred CB% |",
              "|" + "---|" * 15]
        for _, r in main[main.split == split].iterrows():
            ci = f"[{r.macro_f1_lo:.3f}, {r.macro_f1_hi:.3f}]" if pd.notna(r.get("macro_f1_lo")) else "–"
            vals = [fmt(r[c], r.get(f"{c}_sd")) for c in cols]
            L.append(f"| {r.model} | {r.n_seeds} | {fmt(r.dev_macro_f1)} | {vals[0]} | {ci} | " + " | ".join(vals[1:])
                     + f" | {fmt(r.get('pred_cb_rate', np.nan) * 100, d=1)} |")
        L.append("")
    L += ["## Paired bootstrap (macro-F1 difference A − B, significant = CI excludes 0)", "",
          "| Split | A | B | diff | 95% CI | p |", "|---|---|---|---|---|---|"]
    for _, r in pair[pair.significant | pair.model_a.eq(PRETTY[best]) | pair.model_b.eq(PRETTY[best])].iterrows():
        L.append(f"| {r.split} | {r.model_a} | {r.model_b} | {r['diff']:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.p_two_sided:.3f} |")
    L += ["", "## Per outlet (full-train models, seed mean)", "",
          "| Model | Split | Outlet | n | true CB% | pred CB% | Acc | CB recall |", "|---|---|---|---|---|---|---|---|"]
    for _, r in outlet.sort_values(["split", "source", "family"]).iterrows():
        L.append(f"| {r.model} | {r.split} | {r.source} | {int(r.n)} | {r.true_cb_rate*100:.1f} | {r.pred_cb_rate*100:.1f} | "
                 f"{r.accuracy:.3f} | {fmt(r.cb_recall)} |")
    L += ["", "## Correction-scaling ablation (macro-F1, mean ± sd over seeds)", "",
          "| Model | Split | 0% | 25% | 50% | 75% | 100% |", "|---|---|---|---|---|---|---|"]
    for (m, s), g in scal.groupby(["model", "split"]):
        g = g.set_index("level")
        L.append(f"| {m} | {s} | " + " | ".join(fmt(g.macro_f1.get(l), g.macro_f1_sd.get(l)) for l in (0, 25, 50, 75, 100)) + " |")
    L += ["", f"## Errors of {PRETTY[best]} (majority over seeds)", ""]
    L += ["| Split | FP | FN |", "|---|---|---|"]
    for split, g in err.groupby("split"):
        L.append(f"| {split} | {(g.error == 'FP').sum()} | {(g.error == 'FN').sum()} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    gold, meta, preds = load_gold(), load_meta(), load_predictions()
    rng = np.random.default_rng(args.seed)
    idx_cache = {s: rng.integers(0, len(gold[s]), size=(args.n_boot, len(gold[s]))) for s in SPLITS}
    # every model's predictions cover the same gold records; check before bootstrapping on shared indices
    for s in SPLITS:
        cov = preds[preds.split == s].groupby(["family", "cohort", "seed"]).record_id.apply(lambda r: r.isin(gold[s].index).sum())
        assert cov.nunique() == 1 and cov.iloc[0] == len(gold[s]), f"{s}: predictions do not cover all gold records\n{cov}"

    dev_full, dev_scal = dev_scores()
    runs = run_table(preds, gold).merge(dev_scal, on=["family", "level", "seed"], how="left")
    # a fine-tuning run that diverged is visible on dev (macro-F1 near chance); it is kept in runs.csv
    # but left out of the scaling means. The rule uses dev only, never test.
    runs["diverged"] = runs.dev_macro_f1 < 0.5
    runs.to_csv(OUT / "runs.csv", index=False)
    for r in runs[runs.diverged].drop_duplicates(["family", "level", "seed"]).itertuples():
        print(f"diverged run excluded from scaling means: {r.model} level {r.level}% seed {r.seed} (dev macro-F1 {r.dev_macro_f1:.3f})")
    main_ = main_table(runs.drop(columns=["dev_macro_f1", "diverged"]), preds, gold, idx_cache)
    main_.insert(3, "dev_macro_f1", main_.family.map(dev_full))
    main_.to_csv(OUT / "main.csv", index=False)
    pair = paired(preds, gold, idx_cache)
    pair.to_csv(OUT / "paired_bootstrap.csv", index=False)
    outlet = by_outlet(preds, gold, meta)
    outlet.to_csv(OUT / "by_outlet.csv", index=False)
    agree = by_agreement(preds)
    agree.to_csv(OUT / "by_annotator_agreement.csv", index=False)
    scal = scaling(runs[~runs.diverged])
    scal.to_csv(OUT / "scaling.csv", index=False)

    seen = main_[(main_.split == "test_seen") & main_.family.isin(preds.family.unique())]
    best = seen.sort_values("macro_f1").family.iloc[-1]
    err = errors(preds, gold, meta, best)
    err.to_csv(OUT / f"errors_{best}.csv", index=False, encoding="utf-8-sig")
    (OUT / "result.md").write_text(write_md(main_, pair, outlet, scal, best, err), encoding="utf-8")

    show = ["model", "split", "n_seeds", "macro_f1", "macro_f1_lo", "macro_f1_hi", "accuracy", "mcc", "cb_f1", "roc_auc", "pr_auc"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(main_[show].to_string(index=False))
    print(f"\nbest seen-outlet model: {PRETTY[best]}; outputs in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
