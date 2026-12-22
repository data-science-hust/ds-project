"""Compute report statistics and render all figures used in the final DOCX report.

Outputs
  reports/figures/report/*.png   figures (200 dpi)
  reports/review/report_stats.json  every number quoted in the report text/tables
Run from the repository root:  python reports/review/build_report_figures.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "reports" / "figures" / "report"
FIG.mkdir(parents=True, exist_ok=True)
STATS: dict = {}
RNG = np.random.default_rng(2026)

plt.rcParams.update({
    "font.family": ["Calibri", "DejaVu Sans"],
    "font.size": 12.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
C_NON, C_CB = "#4C78A8", "#E45756"
C_SEEN, C_UNSEEN = "#4C78A8", "#F58518"
MODEL_COL = {"LogisticRegression": "#4C78A8", "LinearSVM": "#F58518", "RandomForest": "#54A24B", "XGBoost": "#B279A2"}
MODEL_NAME = {"LogisticRegression": "Logistic Regression", "LinearSVM": "Linear SVM", "RandomForest": "Random Forest", "XGBoost": "XGBoost"}
SPLIT_COL = {"dev": "#4C78A8", "test_seen": "#72B7B2", "test_unseen": "#F58518"}
OUTLET = {"afamily": "aFamily", "2sao": "2Sao", "eva": "Eva", "kenh14": "Kênh14", "cafef": "CafeF", "thanhnien": "Thanh Niên",
          "tuoitre": "Tuổi Trẻ", "dantri": "Dân Trí", "saostar": "SAOstar", "yan": "YAN", "vietnamnet": "VietNamNet", "nhandan": "Nhân Dân"}
SEEN = ["afamily", "2sao", "eva", "kenh14", "cafef", "thanhnien", "tuoitre", "dantri"]
UNSEEN = ["saostar", "yan", "vietnamnet", "nhandan"]


def rd(path, **kw):
    return pd.read_csv(ROOT / path, encoding="utf-8-sig", low_memory=False, **kw)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mf1(y, p):
    return f1_score(y, p, average="macro")


def boot_ci(y, p, n=2000):
    y, p = np.asarray(y), np.asarray(p)
    idx = RNG.integers(0, len(y), (n, len(y)))
    vals = [mf1(y[i], p[i]) for i in idx]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------- data
ds = rd("data/processed/dataset.csv")
ds["published_at"] = pd.to_datetime(ds["published_at"], utc=True, errors="coerce")
gold_files = {"train": "train_subset_gold.csv", "dev": "dev_gold.csv", "test_seen": "test_gold_seen.csv", "test_unseen": "test_gold_unseen.csv"}
gold = pd.concat([rd(f"data/annotations/human/gold/{f}").assign(gold_split=s) for s, f in gold_files.items()])
gold = gold.merge(ds, on="record_id", how="left")
gold["y"] = gold["final_label"].astype(int)
STATS["gold_counts"] = gold.groupby("gold_split")["y"].agg(["size", "sum"]).astype(int).to_dict("index")

# ============================================================== Fig 1: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
    boxes = [
        (1, 20, "Phase 1\nCrawl & clean", "12 outlets\n30,000 raw → 23,600"),
        (17.5, 20, "Phase 2\nLLM experiments", "Gemma 4 / Qwen 3.8\n× thinking × 4 inputs"),
        (34, 20, "Phase 3\nHuman annotation", "dev (1,400) then\ngd2 (8,600)"),
        (50.5, 20, "EVAL1\nLLM vs human", "select config;\nlabel 20,000 train"),
        (67, 20, "Label versions\n& EDA", "gold on 6,400 subset;\nnested 0–100%"),
        (83.5, 20, "ML + EVAL2", "TF-IDF + style\nfeatures; 4 models"),
    ]
    for x, y, head, sub in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 15.5, 12, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#EAF1F8", ec="#4C78A8", lw=1.2))
        ax.text(x + 7.75, y + 8.4, head, ha="center", va="center", fontsize=10.4, weight="bold", color="#1F3B57")
        ax.text(x + 7.75, y + 2.9, sub, ha="center", va="center", fontsize=9.8, color="#333333")
    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + 15.9; x1 = boxes[i + 1][0] - 0.4
        ax.annotate("", xy=(x1, 26), xytext=(x0, 26), arrowprops=dict(arrowstyle="-|>", color="#4C78A8", lw=1.3))
    outs = ["articles_raw.jsonl\ndataset.csv", "llm_dev_*.csv\n(16 conditions)", "gold files\n9,976 labels", "llm_train.csv\n19,994 usable",
            "train_full_corrected\nlabel manifests", "64 models\n128 prediction files"]
    for (x, _, _, _), o in zip(boxes, outs):
        ax.text(x + 7.75, 9.5, o, ha="center", va="center", fontsize=9.3, color="#555555", style="italic",
                bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F7", ec="#CCCCCC", lw=0.6))
        ax.annotate("", xy=(x + 7.75, 13.2), xytext=(x + 7.75, 19.2), arrowprops=dict(arrowstyle="-|>", color="#999999", lw=0.8))
    ax.text(50, 1.8, "Artifacts produced at each stage (connected by stable record_id / annotation_id)", ha="center", fontsize=9.8, color="#777777")
    save(fig, "fig01_pipeline.png")


# ============================================================== Phase 1: crawl
def fig_crawl():
    cs = rd("reports/crawling/crawl_stats.csv")
    fb = rd("reports/crawling/funnel_by_source.csv")
    STATS["crawl_per_source"] = cs[["source", "outlet_group", "inventory_urls", "attempted_urls", "downloaded", "downloaded_without_title", "selected",
                                    "missing_sapo_before_refetch", "sapo_refetched", "missing_sapo", "raw_categories"]].to_dict("records")
    STATS["funnel_per_source"] = fb.to_dict("records")
    tot = {"attempted": int(cs.attempted_urls.sum()), "downloaded": int(cs.downloaded.sum()), "raw": int(cs.selected.sum()),
           "valid": int(fb.valid.sum()), "after_dedup": int(fb.after_dedup.sum()), "split": int(len(ds)), "inventory": int(cs.inventory_urls.sum())}
    STATS["crawl_totals"] = tot
    # funnel
    stages = [("Article URLs attempted", tot["attempted"]), ("Downloaded with title", tot["downloaded"]), ("Selected raw quota", tot["raw"]),
              ("Valid after checks", tot["valid"]), ("After deduplication", tot["after_dedup"]), ("Selected into splits", tot["split"])]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    vals = [v for _, v in stages]
    cols = ["#BFD3E6", "#9EBCDA", "#4C78A8", "#3A6390", "#2C4F75", "#1F3B57"]
    ax.barh(range(len(stages))[::-1], vals, color=cols, height=0.65)
    for i, (lab, v) in enumerate(stages):
        y = len(stages) - 1 - i
        drop = "" if i == 0 else f"  (−{vals[i-1]-v:,})"
        ax.text(v + 400, y, f"{v:,}{drop}", va="center", fontsize=11.0)
    ax.set_yticks(range(len(stages))[::-1]); ax.set_yticklabels([s for s, _ in stages])
    ax.set_xlim(0, 47000); ax.set_xlabel("Articles"); ax.grid(axis="y", visible=False)
    ax.set_title("Data funnel from crawl attempts to the frozen split")
    save(fig, "fig02_funnel.png")

    # per-outlet: attempts vs downloaded vs raw, and inventory size
    order = SEEN + UNSEEN
    c = cs.set_index("source").loc[order]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(order)); w = 0.27
    ax[0].bar(x - w, c.attempted_urls, w, label="Attempted", color="#BFD3E6")
    ax[0].bar(x, c.downloaded, w, label="Downloaded (title)", color="#4C78A8")
    ax[0].bar(x + w, c.selected, w, label="Selected (raw)", color="#1F3B57")
    ax[0].set_xticks(x); ax[0].set_xticklabels([OUTLET[s] for s in order], rotation=55, ha="right", fontsize=10)
    ax[0].axvline(7.5, color="#999", ls="--", lw=0.8); ax[0].text(3.5, 8300, "seen", ha="center", color="#555"); ax[0].text(9.5, 3000, "unseen", ha="center", color="#555")
    ax[0].set_ylabel("Articles"); ax[0].legend(fontsize=9.8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3); ax[0].set_title("Crawl effort per outlet")
    ax[0].set_ylim(0, 9000)
    ax[1].barh([OUTLET[s] for s in order][::-1], (c.inventory_urls / 1000)[::-1], color=[C_SEEN] * 8 + [C_UNSEEN] * 4 if False else ([C_UNSEEN] * 4 + [C_SEEN] * 8))
    ax[1].set_xlabel("Discovered URLs (thousands)"); ax[1].set_title("Discovered URL inventory"); ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig03_crawl_by_outlet.png")


def fig_split():
    order = SEEN + UNSEEN
    d = ds.copy()
    d["part"] = np.where((d.split == "train") & (d.is_human_subset.astype(str).str.lower() == "true"), "train (human subset)",
                         np.where(d.split == "train", "train (LLM-labelled)", d.split))
    tab = d.pivot_table(index="source", columns="part", values="record_id", aggfunc="count", fill_value=0).reindex(order)
    cols = ["train (LLM-labelled)", "train (human subset)", "dev", "test_seen", "test_unseen"]
    colors = ["#BFD3E6", "#4C78A8", "#54A24B", "#72B7B2", "#F58518"]
    STATS["split_table"] = tab[cols].astype(int).to_dict("index")
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    left = np.zeros(len(order))
    for c, col in zip(cols, colors):
        ax.barh([OUTLET[s] for s in order][::-1], tab[c].values[::-1], left=left[::-1], color=col, label=c, height=0.7)
        left += tab[c].values
    ax.set_xlabel("Records"); ax.legend(ncol=3, fontsize=9.8, loc="lower right", bbox_to_anchor=(1.0, -0.42)); ax.grid(axis="y", visible=False)
    ax.set_title("Partition of the 23,600 selected records by outlet")
    save(fig, "fig04_split_by_outlet.png")

    # category + missing sapo
    cat = ds.groupby("category").agg(n=("record_id", "size"), miss=("sapo", lambda s: s.isna().sum() + (s.astype(str).str.strip() == "").sum())).sort_values("n")
    src = ds.groupby("source").agg(n=("record_id", "size"), miss=("sapo", lambda s: s.isna().sum())).reindex(order)
    STATS["missing_sapo_by_split"] = ds.assign(m=ds.sapo.isna()).groupby("split")["m"].sum().astype(int).to_dict()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax[0].barh(cat.index, cat.n, color="#4C78A8"); ax[0].set_title("Records per category group (16 groups)"); ax[0].set_xlabel("Records"); ax[0].grid(axis="y", visible=False)
    for i, v in enumerate(cat.n):
        ax[0].text(v + 40, i, f"{v/len(ds):.1%}", va="center", fontsize=9.2)
    ax[0].set_xlim(0, cat.n.max() * 1.18)
    rate = src.miss / src.n * 100
    ax[1].bar([OUTLET[s] for s in order], rate, color=[C_SEEN] * 8 + [C_UNSEEN] * 4)
    ax[1].set_ylabel("Records without sapo (%)"); ax[1].set_title("Missing sapo by outlet"); ax[1].tick_params(axis="x", rotation=45)
    for lab in ax[1].get_xticklabels():
        lab.set_ha("right")
    for i, v in enumerate(rate):
        if v > 1:
            ax[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9.8)
    fig.tight_layout()
    save(fig, "fig05_category_sapo.png")


# ============================================================== LLM dev experiments
CONFIGS = [("gemma_off", "gemma4_26b_a4b · thinking off"), ("gemma_on", "gemma4_26b_a4b · thinking on"), ("qwen_off", "qwen3-8-27b · thinking off"), ("qwen_on", "qwen3-8-27b · thinking on")]
VARS = [("title", "T"), ("title_category", "TC"), ("title_sapo", "TS"), ("title_sapo_category", "TSC")]


def llm_dev():
    dev_gold = gold[gold.gold_split == "dev"][["record_id", "y", "source", "category"]]
    frames = []
    for f, name in CONFIGS:
        d = rd(f"data/annotations/llm/dev_experiments/{f}.csv")
        d["config"] = f
        frames.append(d)
    llm = pd.concat(frames)
    llm["usable"] = llm["label_usable"].astype(str).str.lower().isin(["true", "1"])
    piv = llm[llm.usable].pivot_table(index="record_id", columns=["config", "input_variant"], values="label", aggfunc="first")
    common = piv.dropna().index.intersection(dev_gold.record_id)
    STATS["llm_common_n"] = int(len(common))
    g = dev_gold.set_index("record_id")
    rows = []
    for f, name in CONFIGS:
        for v, short in VARS:
            sub = llm[(llm.config == f) & (llm.input_variant == v)]
            ans = sub[sub.usable][["record_id", "label"]].merge(dev_gold, on="record_id")
            pred_c = piv.loc[common, (f, v)].astype(int)
            yc = g.loc[common, "y"]
            rows.append(dict(config=f, name=name, variant=short, total=len(sub), errors=int((~sub.usable).sum()),
                             pos_rate=float(sub[sub.usable].label.astype(int).mean()),
                             common_f1=mf1(yc, pred_c), common_acc=accuracy_score(yc, pred_c),
                             cb_recall=float(((pred_c == 1) & (yc == 1)).sum() / (yc == 1).sum()),
                             cb_precision=float(((pred_c == 1) & (yc == 1)).sum() / max((pred_c == 1).sum(), 1)),
                             answered_n=len(ans), answered_f1=mf1(ans.y, ans.label.astype(int)), answered_acc=accuracy_score(ans.y, ans.label.astype(int)),
                             kappa=cohen_kappa_score(yc, pred_c)))
    res = pd.DataFrame(rows)
    STATS["llm_dev"] = res.to_dict("records")
    STATS["dev_gold_pos_rate"] = float(dev_gold.y.mean())
    # bootstrap CI of best vs runner up (paired) on common set
    best = piv.loc[common, ("gemma_off", "title_sapo_category")].astype(int).values
    yv = g.loc[common, "y"].values
    diffs = {}
    for f, v in [("gemma_off", "title_sapo"), ("gemma_off", "title"), ("gemma_on", "title_sapo"), ("qwen_off", "title_category")]:
        other = piv.loc[common, (f, v)].astype(int).values
        idx = RNG.integers(0, len(yv), (2000, len(yv)))
        d = np.array([mf1(yv[i], best[i]) - mf1(yv[i], other[i]) for i in idx])
        diffs[f"{f}|{v}"] = dict(diff=float(mf1(yv, best) - mf1(yv, other)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    STATS["llm_best_paired_bootstrap"] = diffs
    STATS["llm_best_ci"] = boot_ci(yv, best)

    # heatmap
    mat = res.pivot(index="name", columns="variant", values="common_f1").reindex([n for _, n in CONFIGS])[["T", "TC", "TS", "TSC"]]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1, 1.15]})
    im = ax[0].imshow(mat.values, cmap="Blues", vmin=0.64, vmax=0.80)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["T", "TC", "TS", "TSC"]); ax[0].set_yticks(range(4)); ax[0].set_yticklabels(mat.index)
    ax[0].grid(False)
    for i in range(4):
        for j in range(4):
            v = mat.values[i, j]
            ax[0].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=11.0, color="white" if v > 0.75 else "#222",
                       weight="bold" if (i == 0 and j == 3) else "normal")
    ax[0].set_title(f"Macro-F1 vs human gold (common set, n={len(common):,})")
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.03)
    # positive rate vs human rate
    x = np.arange(4); w = 0.2
    for k, (f, name) in enumerate(CONFIGS):
        r = res[res.config == f].set_index("variant").loc[["T", "TC", "TS", "TSC"]]
        ax[1].bar(x + (k - 1.5) * w, r.pos_rate * 100, w, label=name, color=["#1F3B57", "#4C78A8", "#B279A2", "#E7BAD8"][k])
    ax[1].axhline(dev_gold.y.mean() * 100, color=C_CB, ls="--", lw=1.2)
    ax[1].text(3.55, dev_gold.y.mean() * 100 + 0.8, f"human gold {dev_gold.y.mean():.1%}", color=C_CB, ha="right", fontsize=9.8)
    ax[1].set_xticks(x); ax[1].set_xticklabels(["T", "TC", "TS", "TSC"]); ax[1].set_ylabel("Predicted clickbait (%)")
    ax[1].set_ylim(0, 52); ax[1].legend(fontsize=9.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1)); ax[1].set_title("Clickbait rate predicted by each condition")
    fig.tight_layout()
    save(fig, "fig06_llm_dev_heatmap.png")

    # confusion + disagreement by source for best config (answered set)
    sub = llm[(llm.config == "gemma_off") & (llm.input_variant == "title_sapo_category") & llm.usable][["record_id", "label"]].merge(dev_gold, on="record_id")
    sub["pred"] = sub.label.astype(int)
    cm = confusion_matrix(sub.y, sub.pred)
    STATS["llm_best_cm"] = cm.tolist()
    bysrc = sub.groupby("source").apply(lambda d: pd.Series({"fp": int(((d.pred == 1) & (d.y == 0)).sum()), "fn": int(((d.pred == 0) & (d.y == 1)).sum()), "n": len(d)}))
    bysrc = bysrc.reindex(SEEN)
    STATS["llm_best_by_source"] = bysrc.to_dict("index")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [0.8, 1.4]})
    plot_cm(ax[0], cm, "gemma4_26b_a4b (off, TSC) vs gold", ["Non-CB", "CB"], ylabel="Human gold", xlabel="LLM label")
    x = np.arange(len(SEEN))
    ax[1].bar(x, bysrc.fp / bysrc.n * 100, color="#F2B701", label="LLM 1, human 0 (FP)")
    ax[1].bar(x, bysrc.fn / bysrc.n * 100, bottom=bysrc.fp / bysrc.n * 100, color=C_CB, label="LLM 0, human 1 (FN)")
    ax[1].set_xticks(x); ax[1].set_xticklabels([OUTLET[s] for s in SEEN], rotation=30, ha="right")
    ax[1].set_ylabel("Disagreement rate (%)"); ax[1].legend(fontsize=9.8); ax[1].set_title("LLM–human disagreement on dev by outlet")
    fig.tight_layout()
    save(fig, "fig09_eval1_errors.png")
    return res


def eval1_groups():
    m = rd("reports/eval1/metrics_by_group.csv")
    m = m[m.variant == "TSC"].copy()
    m["pos"] = m.tp + m.fn
    m["neg"] = m.tn + m.fp
    STATS["eval1_groups_tsc"] = m[["dimension", "group", "n", "pos", "neg", "accuracy", "macro_f1", "recall_1", "precision_1"]].round(4).to_dict("records")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})
    for a, dim, title in [(ax[0], "source", "By outlet"), (ax[1], "category", "By category")]:
        d = m[m.dimension == dim].sort_values("recall_1")
        small = d.pos < 5
        labels = [f"{OUTLET.get(g, g)} ({pos} CB{', too few' if pos < 5 else ''})" for g, pos in zip(d.group, d.pos)]
        cols = ["#CCCCCC" if sm else C_CB for sm in small]
        a.barh(labels, d.recall_1 * 100, color=cols)
        a.scatter(d.accuracy * 100, labels, color="#1F3B57", s=22, zorder=3, label="accuracy")
        a.set_xlim(0, 100); a.set_xlabel("Clickbait recall of the LLM (%)"); a.set_title(title); a.grid(axis="y", visible=False)
    ax[0].legend(fontsize=9, loc="lower right")
    fig.suptitle("EVAL1: where gemma4_26b_a4b (thinking off, TSC) misses clickbait on dev", fontsize=13, weight="bold")
    fig.tight_layout()
    save(fig, "fig09b_eval1_groups.png")


def plot_cm(ax, cm, title, labels, ylabel="True", xlabel="Predicted"):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cmn[i, j]:.0%})", ha="center", va="center", color="white" if cmn[i, j] > 0.55 else "#222", fontsize=11.0)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(False)


# ============================================================== Human annotation
def human():
    out = []
    for phase in ["dev", "gd2"]:
        a = rd(f"data/annotations/human/{phase}/adjudication_log.csv")
        raw = rd(f"data/annotations/human/{phase}/human_annotations_raw.csv")
        for ch, d in a.groupby("chunk"):
            d2 = d.dropna(subset=["label_a", "label_b"])
            la, lb = d2.label_a.astype(int), d2.label_b.astype(int)
            out.append(dict(phase=phase, chunk=ch, n=len(d), agree=float((la == lb).mean()), kappa=float(cohen_kappa_score(la, lb)),
                            adjudicated=int((d.status == "adjudicated").sum())))
        STATS[f"human_{phase}_status"] = a.status.value_counts().to_dict()
        STATS[f"human_{phase}_elapsed_median_s"] = float(raw.elapsed_ms.median() / 1000)
        STATS[f"human_{phase}_raw_pos_rate"] = float(raw.label.mean())
        STATS[f"human_{phase}_flag_rate"] = float(raw.review_flag.astype(str).str.lower().isin(["true", "1"]).mean())
        # annotator-level positive rates
        STATS[f"human_{phase}_annotator_pos"] = raw.groupby("annotator_id").label.mean().round(4).to_dict()
        # direction of disagreements
        d2 = a.dropna(subset=["label_a", "label_b"])
        dis = d2[d2.label_a != d2.label_b]
        dis_final = dis.final_label.dropna().astype(int)
        STATS[f"human_{phase}_disagree_final_pos"] = float(dis_final.mean())
    ch = pd.DataFrame(out)
    STATS["human_chunks"] = ch.to_dict("records")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(ch))
    colors = [C_SEEN if p == "dev" else "#54A24B" for p in ch.phase]
    ax[0].bar(x, ch.kappa, color=colors, width=0.7)
    ax[0].plot(x, ch.agree, "o", color="#333", ms=4, label="raw agreement")
    asg = rd("data/annotations/human/annotation_assignment.csv").set_index("chunk")
    pair = [f"{asg.loc[c, 'annotator_1']}–{asg.loc[c, 'annotator_2']}" for c in ch.chunk]
    ax[0].set_xticks(x); ax[0].set_xticklabels(pair, fontsize=8.5, rotation=90)
    ax[0].axvline(8.5, color="#999", ls="--", lw=0.8)
    ax[0].text(4, 0.95, "Phase 1: dev", ha="center", fontsize=11.0, color=C_SEEN); ax[0].text(13, 0.95, "Phase 2: gd2", ha="center", fontsize=11.0, color="#54A24B")
    ax[0].set_ylim(0, 1.02); ax[0].set_ylabel("Cohen's κ (bars) / agreement (dots)"); ax[0].legend(fontsize=9.8, loc="lower right")
    ax[0].set_title("Inter-annotator agreement per chunk (before adjudication)")
    # gold label prevalence per split with wilson
    order = ["train", "dev", "test_seen", "test_unseen"]
    gc = gold.groupby("gold_split").y.agg(["sum", "size"]).reindex(order)
    rates = gc["sum"] / gc["size"]
    ci = np.array([wilson(k, n) for k, n in zip(gc["sum"], gc["size"])])
    STATS["gold_rate_ci"] = {s: [float(r), float(l), float(h)] for s, r, (l, h) in zip(order, rates, ci)}
    lab = ["train subset", "dev", "test seen", "test unseen"]
    ax[1].bar(lab, rates * 100, color=["#4C78A8", "#54A24B", "#72B7B2", "#F58518"])
    for i, (r, n) in enumerate(zip(rates, gc["size"])):
        ax[1].text(i, r * 100 + 1.5, f"{r:.1%}\nn={n:,}", ha="center", fontsize=9.8)
    ax[1].set_ylim(0, 60); ax[1].set_ylabel("Clickbait in gold (%)"); ax[1].set_title("Gold clickbait prevalence")
    fig.tight_layout()
    save(fig, "fig07_human_agreement.png")

    # annotation flow figure: status per phase
    fig, ax = plt.subplots(figsize=(8, 2.4))
    cats = ["auto", "adjudicated", "data_issue", "excluded"]
    colors = ["#4C78A8", "#F58518", "#B279A2", "#E45756"]
    for i, phase in enumerate(["dev", "gd2"]):
        s = STATS[f"human_{phase}_status"]; tot = sum(s.values()); left = 0
        for c, col in zip(cats, colors):
            v = s.get(c, 0)
            ax.barh(i, v / tot * 100, left=left, color=col, label=c if i == 0 else None, height=0.55)
            if v / tot > 0.04:
                ax.text(left + v / tot * 50, i, f"{v:,}", ha="center", va="center", color="white", fontsize=11.0)
            left += v / tot * 100
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Phase 1 – dev\n(1,400)", "Phase 2 – gd2\n(8,600)"]); ax.invert_yaxis()
    ax.set_xlabel("Share of records (%)"); ax.legend(ncol=4, fontsize=9.8, loc="lower center", bbox_to_anchor=(0.5, -0.42)); ax.grid(axis="y", visible=False)
    ax.set_title("Resolution status of annotated records")
    save(fig, "fig08_human_status.png")


# ============================================================== Label construction (train)
def label_construction():
    tr = rd("data/processed/train_full_corrected.csv")
    sub = tr[tr.is_human_subset.astype(str).str.lower() == "true"]
    both = sub.dropna(subset=["gold_label", "llm_label"])
    both = both[both.llm_label.isin([0, 1, 0.0, 1.0])]
    cm = confusion_matrix(both.gold_label.astype(int), both.llm_label.astype(int))
    STATS["train_subset_llm_vs_gold_cm"] = cm.tolist()
    STATS["train_subset_llm_vs_gold_f1"] = mf1(both.gold_label.astype(int), both.llm_label.astype(int))
    STATS["train_subset_llm_vs_gold_n"] = int(len(both))
    STATS["train_label_counts"] = tr.label.value_counts().astype(int).to_dict()
    STATS["train_corrected"] = int(tr.is_corrected.astype(str).str.lower().isin(["true", "1"]).sum())
    out = tr[tr.is_human_subset.astype(str).str.lower() != "true"]
    STATS["train_nonsubset_pos_rate"] = float(out.label.mean())
    STATS["train_subset_final_pos_rate"] = float(sub.label.mean())
    STATS["train_subset_llm_pos_rate"] = float(both.llm_label.mean())
    llmtr = rd("data/annotations/llm/llm_train.csv")
    STATS["llm_train_usable"] = int(llmtr.label_usable.astype(str).str.lower().isin(["true", "1"]).sum())
    STATS["llm_train_variant_used"] = llmtr.input_variant_used.value_counts(dropna=False).to_dict()
    # fig: LLM vs gold on train subset + label composition of corrected train per source
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"width_ratios": [0.8, 1.5]})
    plot_cm(ax[0], cm, f"LLM vs gold on train subset (n={len(both):,})", ["Non-CB", "CB"], ylabel="Human gold", xlabel="LLM label")
    rate = tr.groupby(["source", tr.is_human_subset.astype(str).str.lower() == "true"]).label.mean().unstack()
    rate = rate.reindex(SEEN)
    llm_rate_sub = both.groupby("source").llm_label.mean().reindex(SEEN)
    x = np.arange(len(SEEN)); w = 0.27
    ax[1].bar(x - w, llm_rate_sub * 100, w, color="#BFD3E6", label="subset, LLM label")
    ax[1].bar(x, rate[True] * 100, w, color="#4C78A8", label="subset, human gold")
    ax[1].bar(x + w, rate[False] * 100, w, color="#F2B701", label="outside subset, LLM label")
    ax[1].set_xticks(x); ax[1].set_xticklabels([OUTLET[s] for s in SEEN], rotation=30, ha="right")
    ax[1].set_ylabel("Clickbait label (%)"); ax[1].legend(fontsize=9.8, ncol=1, loc="upper right"); ax[1].set_title("Label prevalence in the corrected training set")
    ax[1].set_ylim(0, 85)
    fig.tight_layout()
    save(fig, "fig10_label_construction.png")


# ============================================================== EDA on human-gold corpus
CUES = {
    "question mark ( ? )": r"\?",
    "exclamation ( ! )": r"!",
    "quotation marks": r"[\"“”‘’]",
    "ellipsis ( … / ... )": r"…|\.\.\.",
    "colon ( : )": r":",
    "digit": r"\d",
    "demonstrative (này/đó/ấy)": r"(?i)(?<!\w)(này|đó|ấy|kia)(?!\w)",
    "wh-word (gì/ai/sao/nào)": r"(?i)(?<!\w)(gì|ai|sao|nào|thế nào|ra sao|vì sao)(?!\w)",
    "reader address (bạn)": r"(?i)(?<!\w)bạn(?!\w)",
    "emotion/surprise word": r"(?i)(bất ngờ|sốc|choáng|ngỡ ngàng|xôn xao|gây sốt|bật khóc|rùng mình|ngã ngửa|sững sờ|gây bão)",
    "reveal word (hé lộ/tiết lộ/sự thật)": r"(?i)(hé lộ|tiết lộ|sự thật|bí mật|lý do|nguyên nhân|danh tính)",
}


def tokenize(t):
    t = str(t).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return [w for w in t.split() if not w.isdigit()]


def eda():
    g = gold.copy()
    g["chars"] = g.title.str.len()
    g["words"] = g.title.str.split().str.len()
    STATS["eda_len"] = g.groupby("y")[["chars", "words"]].agg(["mean", "median"]).round(2).to_dict()
    from scipy.stats import mannwhitneyu
    STATS["eda_len_mwu_p"] = float(mannwhitneyu(g[g.y == 1].words, g[g.y == 0].words).pvalue)
    # source rates (all gold)
    order = SEEN + UNSEEN
    sr = g.groupby("source").y.agg(["sum", "size"]).reindex(order)
    sr["rate"] = sr["sum"] / sr["size"]
    sr[["lo", "hi"]] = [wilson(k, n) for k, n in zip(sr["sum"], sr["size"])]
    STATS["eda_source_rate"] = sr.round(4).to_dict("index")
    cr = g.groupby("category").y.agg(["sum", "size"])
    cr["rate"] = cr["sum"] / cr["size"]
    cr[["lo", "hi"]] = [wilson(k, n) for k, n in zip(cr["sum"], cr["size"])]
    cr = cr.sort_values("rate")
    STATS["eda_category_rate"] = cr.round(4).to_dict("index")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    s2 = sr.sort_values("rate")
    ax[0].barh([OUTLET[s] for s in s2.index], s2.rate * 100, color=[C_UNSEEN if s in UNSEEN else C_SEEN for s in s2.index])
    for i, v in enumerate(s2.rate):
        ax[0].text(v * 100 + 1, i, f"{v:.0%}", va="center", fontsize=8.5, color="#444")
    ax[0].set_xlabel("Clickbait in human gold (%)"); ax[0].set_title("Clickbait prevalence by outlet"); ax[0].grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=C_SEEN, label="in-domain"), Patch(color=C_UNSEEN, label="out-of-domain")], fontsize=9.8, loc="lower right")
    ax[1].barh(cr.index, cr.rate * 100, color="#54A24B")
    for i, (v, n) in enumerate(zip(cr.rate, cr["size"])):
        ax[1].text(v * 100 + 1, i, f"{v:.0%} (n={n:,})", va="center", fontsize=8.5, color="#444")
    ax[1].set_xlim(0, 112); ax[1].set_xlabel("Clickbait in human gold (%)"); ax[1].set_title("Clickbait prevalence by category"); ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig11_eda_prevalence.png")

    # length distributions
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for y, col, lab in [(0, C_NON, "non-clickbait"), (1, C_CB, "clickbait")]:
        ax[0].hist(g[g.y == y].words, bins=np.arange(2, 45, 1), alpha=0.55, color=col, density=True, label=lab)
        ax[1].hist(g[g.y == y].chars, bins=np.arange(10, 200, 5), alpha=0.55, color=col, density=True, label=lab)
    for a, t, xl in [(ax[0], "Headline length in syllable tokens", "Whitespace tokens"), (ax[1], "Headline length in characters", "Characters")]:
        a.set_title(t); a.set_xlabel(xl); a.set_ylabel("Density"); a.legend(fontsize=9.8)
    fig.tight_layout()
    save(fig, "fig12_eda_length.png")

    # cues
    rows = []
    for name, pat in CUES.items():
        has = g.title.str.contains(pat, regex=True)
        p1, p0 = has[g.y == 1].mean(), has[g.y == 0].mean()
        rows.append(dict(cue=name, cb=p1, non=p0, cb_rate_given_cue=g[has].y.mean(), n_cue=int(has.sum())))
    cue = pd.DataFrame(rows).sort_values("cb")
    STATS["eda_cues"] = cue.round(4).to_dict("records")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    yy = np.arange(len(cue))
    ax.barh(yy + 0.2, cue.non * 100, 0.4, color=C_NON, label="non-clickbait")
    ax.barh(yy - 0.2, cue.cb * 100, 0.4, color=C_CB, label="clickbait")
    ax.set_yticks(yy); ax.set_yticklabels(cue.cue); ax.set_xlabel("Headlines containing the cue (%)"); ax.legend(fontsize=9.8, loc="lower right")
    ax.grid(axis="y", visible=False); ax.set_title("Surface cues by gold label (9,976 human-labelled headlines)")
    save(fig, "fig13_eda_cues.png")

    # log-odds (Monroe et al. 2008) unigram + bigram
    def grams(t):
        w = tokenize(t)
        return w + [" ".join(p) for p in zip(w, w[1:])]
    c1, c0 = Counter(), Counter()
    for t, y in zip(g.title, g.y):
        (c1 if y == 1 else c0).update(set(grams(t)))
    prior = c1 + c0
    a0 = sum(prior.values()) * 0.01 / max(len(prior), 1)
    n1, n0, a = sum(c1.values()), sum(c0.values()), sum(prior.values())
    scores = {}
    for w, cnt in prior.items():
        if cnt < 15:
            continue
        aw = prior[w] / a * 1000
        l1 = math.log((c1[w] + aw) / (n1 + 1000 - c1[w] - aw))
        l0 = math.log((c0[w] + aw) / (n0 + 1000 - c0[w] - aw))
        var = 1 / (c1[w] + aw) + 1 / (c0[w] + aw)
        scores[w] = (l1 - l0) / math.sqrt(var)
    sc = pd.Series(scores).sort_values()
    top = pd.concat([sc.head(15), sc.tail(15)])
    STATS["eda_logodds_top_cb"] = sc.tail(15)[::-1].round(2).to_dict()
    STATS["eda_logodds_top_non"] = sc.head(15).round(2).to_dict()
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(range(len(top)), top.values, color=[C_NON if v < 0 else C_CB for v in top.values])
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=11.0)
    ax.axvline(0, color="#555", lw=0.8); ax.set_xlabel("Weighted log-odds z-score (← non-clickbait | clickbait →)")
    ax.set_title("Most class-distinctive syllable n-grams in human gold"); ax.grid(axis="y", visible=False)
    save(fig, "fig14_eda_logodds.png")

    # stylometric effect sizes on train subset gold
    try:
        from ds_project.features.stylometric import WarsawStylometricExtractor
        t = g[g.gold_split == "train"][["title", "sapo", "y"]].reset_index(drop=True)
        fx = WarsawStylometricExtractor().fit(t[["title", "sapo"]]).transform_df(t[["title", "sapo"]])
        eff = {}
        for c in fx.columns:
            a1, a0_ = fx[c][t.y == 1], fx[c][t.y == 0]
            sd = math.sqrt((a1.var() + a0_.var()) / 2)
            eff[c] = float((a1.mean() - a0_.mean()) / sd) if sd > 0 else 0.0
        e = pd.Series(eff).sort_values()
        STATS["stylometric_cohens_d"] = e.round(3).to_dict()
        fig, ax = plt.subplots(figsize=(8, 5.6))
        ax.barh(e.index, e.values, color=[C_NON if v < 0 else C_CB for v in e.values])
        ax.axvline(0, color="#555", lw=0.8); ax.set_xlabel("Cohen's d (clickbait − non-clickbait)")
        ax.set_title("Effect size of the 25 stylometric features (train subset gold, n=6,389)"); ax.grid(axis="y", visible=False)
        for lim in (-0.2, 0.2):
            ax.axvline(lim, color="#BBB", ls=":", lw=0.8)
        save(fig, "fig16_stylometric_effect.png")
    except Exception as exc:  # pragma: no cover
        STATS["stylometric_error"] = repr(exc)

    # sequence lengths
    z = np.load(ROOT / "data/processed/sequence/train.npz", allow_pickle=True)
    STATS["seq_len"] = dict(mean=float(z["lengths"].mean()), p99=float(np.percentile(z["lengths"], 99)), max=int(z["lengths"].max()))


# ============================================================== ML
def ml():
    bench = rd("reports/ml/ml_input_variants_benchmark.csv")
    bench = bench[bench.model.isin(MODEL_COL)]
    STATS["bench"] = bench[["variant", "model", "features_dim", "accuracy", "macro_f1", "clickbait_f1"]].to_dict("records")
    variants = list(dict.fromkeys(bench.variant))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    x = np.arange(len(MODEL_COL)); w = 0.26
    vcol = ["#BFD3E6", "#F2B701", "#1F3B57"]
    vlab = ["V1: TF-IDF", "V2: 25 stylometric", "V3: TF-IDF + stylometric"]
    for k, v in enumerate(variants):
        b = bench[bench.variant == v].set_index("model").reindex(list(MODEL_COL))
        ax.bar(x + (k - 1) * w, b.macro_f1, w, color=vcol[k], label=vlab[k])
        for i, val in enumerate(b.macro_f1):
            ax.text(i + (k - 1) * w, val + 0.004, f"{val:.3f}", ha="center", fontsize=8.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([MODEL_NAME[m] for m in MODEL_COL]); ax.set_ylim(0.6, 0.84); ax.set_ylabel("Dev macro-F1")
    ax.legend(fontsize=9.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12)); ax.set_title("Input-variant benchmark (default hyper-parameters, threshold 0.5)")
    save(fig, "fig17_variant_benchmark.png")

    tune = rd("reports/ml/hyperparameter_tuning_results.csv")
    STATS["tuning"] = tune.round(4).to_dict("records")
    best = json.loads((ROOT / "reports/ml/best_hyperparameters.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for k, m in enumerate(MODEL_COL):
        t = tune[tune.model == m]
        jit = RNG.uniform(-0.12, 0.12, len(t))
        ax[0].scatter(k + jit - 0.15, t.default_macro_f1, s=18, color="#BBBBBB", zorder=3, label="threshold 0.5" if k == 0 else None)
        ax[0].scatter(k + jit + 0.15, t.tuned_macro_f1, s=18, color=MODEL_COL[m], zorder=3, label="tuned threshold" if k == 0 else None)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([MODEL_NAME[m] for m in MODEL_COL]); ax[0].set_ylabel("Dev macro-F1")
    ax[0].set_title(f"All {len(tune)} tuning configurations"); ax[0].legend(fontsize=9.8, loc="lower right")
    # dumbbell bench V3 default -> tuned best
    v3 = bench[bench.variant == variants[-1]].set_index("model")
    for k, m in enumerate(MODEL_COL):
        a, b = v3.loc[m, "macro_f1"], best[m]["metrics"]["macro_f1"]
        ax[1].plot([a, b], [k, k], color="#CCC", lw=3, zorder=1)
        ax[1].scatter([a], [k], color="#BBBBBB", s=50, zorder=2)
        ax[1].scatter([b], [k], color=MODEL_COL[m], s=60, zorder=3)
        ax[1].text(b + 0.004, k, f"{b:.3f} (+{b-a:.3f})", va="center", fontsize=10.4)
    ax[1].set_yticks(range(4)); ax[1].set_yticklabels([MODEL_NAME[m] for m in MODEL_COL]); ax[1].set_xlim(0.67, 0.86)
    ax[1].set_xlabel("Dev macro-F1"); ax[1].set_title("V3 default → tuned (params + threshold)"); ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig18_tuning.png")

    # final models on test via predictions
    man = rd("data/manifests/model_manifest.csv")
    full = man[man.training_cohort.astype(str).str.contains("full")]
    STATS["manifest_full"] = full.round(4).to_dict("records")
    gs = gold[gold.gold_split == "test_seen"][["record_id", "y", "source"]]
    gu = gold[gold.gold_split == "test_unseen"][["record_id", "y", "source"]]
    res, per_src, cms = [], [], {}
    preds = {}
    for m in MODEL_COL:
        stem = m.lower()
        for kind, gg in [("seen", gs), ("unseen", gu)]:
            p = rd(f"predictions/{stem}_full_train_test_{kind}.csv").merge(gg, on="record_id")
            preds[(m, kind)] = p
            lo, hi = boot_ci(p.y, p.predicted_label)
            res.append(dict(model=m, set=kind, n=len(p), macro_f1=mf1(p.y, p.predicted_label), acc=accuracy_score(p.y, p.predicted_label),
                            cb_f1=f1_score(p.y, p.predicted_label), lo=lo, hi=hi, pred_pos=float(p.predicted_label.mean()), true_pos=float(p.y.mean())))
            cms[(m, kind)] = confusion_matrix(p.y, p.predicted_label)
            for s, d in p.groupby("source"):
                per_src.append(dict(model=m, source=s, n=len(d), acc=accuracy_score(d.y, d.predicted_label),
                                    macro_f1=mf1(d.y, d.predicted_label) if d.y.nunique() > 1 else np.nan,
                                    cb_recall=float(((d.predicted_label == 1) & (d.y == 1)).sum() / max((d.y == 1).sum(), 1)),
                                    pred_pos=float(d.predicted_label.mean()), true_pos=float(d.y.mean())))
    res = pd.DataFrame(res); per_src = pd.DataFrame(per_src)
    STATS["final_test"] = res.round(4).to_dict("records")
    STATS["final_per_source"] = per_src.round(4).to_dict("records")
    STATS["final_cm"] = {f"{m}|{k}": v.tolist() for (m, k), v in cms.items()}
    # paired bootstrap: LR vs others
    pb = {}
    for kind in ["seen", "unseen"]:
        base = preds[("LogisticRegression", kind)].sort_values("record_id")
        y = base.y.values; pl = base.predicted_label.values
        idx = RNG.integers(0, len(y), (2000, len(y)))
        for m in ["LinearSVM", "RandomForest", "XGBoost"]:
            po = preds[(m, kind)].sort_values("record_id").predicted_label.values
            d = np.array([mf1(y[i], pl[i]) - mf1(y[i], po[i]) for i in idx])
            pb[f"LR-{m}|{kind}"] = dict(diff=float(mf1(y, pl) - mf1(y, po)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    STATS["final_paired_bootstrap"] = pb

    dev = {m: best[m]["metrics"]["macro_f1"] for m in MODEL_COL}
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(4); w = 0.26
    ax.bar(x - w, [dev[m] for m in MODEL_COL], w, color=SPLIT_COL["dev"], label="dev (selection set)")
    for i, m in enumerate(MODEL_COL):
        ax.text(i - w, dev[m] + 0.003, f"{dev[m]:.3f}", ha="center", fontsize=8, rotation=90)
    for k, (kind, col) in enumerate([("seen", SPLIT_COL["test_seen"]), ("unseen", SPLIT_COL["test_unseen"])]):
        r = res[res.set == kind].set_index("model").reindex(list(MODEL_COL))
        ax.bar(x + k * w, r.macro_f1, w, color=col, label=f"test {kind}")
        for i, v in enumerate(r.macro_f1):
            ax.text(i + k * w, v + 0.003, f"{v:.3f}", ha="center", fontsize=8, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([MODEL_NAME[m] for m in MODEL_COL]); ax.set_ylim(0.6, 0.88); ax.set_ylabel("Macro-F1")
    ax.legend(fontsize=9.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1)); ax.set_title("Tuned V3 models trained on the 20,000-record corrected set")
    save(fig, "fig19_final_results.png")

    # per-source heatmap (accuracy & cb recall) for test sets
    order = SEEN + UNSEEN
    acc = per_src.pivot(index="model", columns="source", values="acc").reindex(index=list(MODEL_COL), columns=order)
    rec = per_src.pivot(index="model", columns="source", values="cb_recall").reindex(index=list(MODEL_COL), columns=order)
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.6))
    for a, mat, title in [(ax[0], acc, "Accuracy per outlet (test seen | test unseen)"), (ax[1], rec, "Clickbait recall per outlet")]:
        a.imshow(mat.values, cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                a.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=9.8)
        a.set_yticks(range(4)); a.set_yticklabels([MODEL_NAME[m] for m in MODEL_COL], fontsize=9.8)
        a.set_xticks(range(len(order))); a.set_xticklabels([OUTLET[s] for s in order], fontsize=9.8); a.grid(False)
        a.axvline(7.5, color="black", lw=1.5); a.set_title(title)
    fig.tight_layout()
    save(fig, "fig20_per_outlet.png")

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    plot_cm(ax[0], cms[("LogisticRegression", "seen")], "LR – test seen", ["Non-CB", "CB"], ylabel="Human gold")
    plot_cm(ax[1], cms[("LogisticRegression", "unseen")], "LR – test unseen", ["Non-CB", "CB"], ylabel="Human gold")
    fig.tight_layout()
    save(fig, "fig21_confusion_lr.png")

    # scaling
    summ = rd("reports/ml/scaling_ablation_summary.csv")
    runs = rd("reports/ml/scaling_ablation_runs.csv")
    STATS["scaling_summary"] = summ.round(4).to_dict("records")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    sets = [("macro_f1", "Dev", "dev_macro_f1"), ("test_seen_macro_f1", "Test seen", "test_seen_macro_f1"), ("test_unseen_macro_f1", "Test unseen", "test_unseen_macro_f1")]
    for a, (col, title, mcol) in zip(ax, sets):
        for m in MODEL_COL:
            s = summ[summ.model == m].sort_values("correction_level")
            lv = s.correction_level.values
            lv = lv * 100 if lv.max() <= 1 else lv
            mu, sd = s[f"{col}_mean"].to_numpy(), s[f"{col}_std"].to_numpy()
            a.fill_between(lv, mu - sd, mu + sd, color=MODEL_COL[m], alpha=0.12, lw=0)
            a.plot(lv, mu, marker="o", ms=4, color=MODEL_COL[m], label=MODEL_NAME[m])
            ref = full[full.model_family.astype(str).str.lower().str.replace("_", "") == m.lower()]
            if len(ref):
                a.axhline(ref[mcol].iloc[0], color=MODEL_COL[m], ls=":", lw=1)
        a.set_title(title); a.set_xlabel("Disagreements corrected (%)"); a.set_xticks([0, 25, 50, 75, 100])
    ax[0].set_ylabel("Macro-F1 (mean of 3 seeds)")
    ax[1].legend(fontsize=9.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
    fig.text(0.5, -0.03, "Dotted lines: same model trained on the full 20,000-record corrected set (reference, not part of the ablation).", ha="center", fontsize=9.8, color="#555")
    fig.tight_layout()
    save(fig, "fig22_scaling_curves.png")

    # gain bars
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    x = np.arange(4); w = 0.26
    gains = {}
    for k, (col, title, _) in enumerate(sets):
        vals = []
        for m in MODEL_COL:
            s = summ[summ.model == m].set_index("correction_level")[f"{col}_mean"]
            vals.append(s.iloc[-1] - s.iloc[0])
        gains[title] = dict(zip(MODEL_COL, vals))
        ax.bar(x + (k - 1) * w, np.array(vals) * 100, w, color=["#4C78A8", "#72B7B2", "#F58518"][k], label=title)
        for i, v in enumerate(vals):
            ax.text(i + (k - 1) * w, v * 100 + 0.1, f"+{v*100:.1f}", ha="center", fontsize=9.2)
    STATS["scaling_gain"] = gains
    ax.set_xticks(x); ax.set_xticklabels([MODEL_NAME[m] for m in MODEL_COL]); ax.set_ylabel("Δ macro-F1, 100% − 0% (points)")
    ax.legend(fontsize=9.8, ncol=3, loc="upper left"); ax.set_title("Gain from correcting all 1,325 LLM–gold disagreements in the 6,400 subset")
    ax.set_ylim(0, 7.6)
    save(fig, "fig23_scaling_gain.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_crawl()
    fig_split()
    llm_dev()
    eval1_groups()
    human()
    label_construction()
    eda()
    ml()
    def clean(o):
        if isinstance(o, dict):
            return {("|".join(map(str, k)) if isinstance(k, tuple) else (k if isinstance(k, (str, int, float, bool)) or k is None else str(k))): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o
    STATS = clean(STATS)
    (ROOT / "reports/review/report_stats.json").write_text(json.dumps(STATS, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
