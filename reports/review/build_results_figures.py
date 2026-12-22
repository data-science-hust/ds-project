"""Render the EVAL2 result figures of the IEEE paper (paper.tex, Section V) in print style.

Reads reports/eval2/*.csv (written by scripts/run_eval2.py) and writes
report_latex/figures/fig15_results.png, fig16_scaling.png, fig17_outlets.png.
Same typography and colour roles as build_paper_figures.py: seen / unseen outlets in
pastel sage / peach (as in Fig. 11), and one fixed pastel colour per model where models are compared.

Run from the repository root:  python reports/review/build_results_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "reports" / "eval2"
OUT = ROOT / "report_latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL_W = 3.5
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
    "axes.labelcolor": "#1a1a1a", "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "x",
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.handletextpad": 0.5, "savefig.dpi": 600, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
C_IN, C_IN_D = "#a8d5ba", "#4f9a6c"     # seen outlets: pastel sage + darker outline (as Fig. 11)
C_OUT, C_OUT_D = "#f9d3a5", "#d08a45"   # unseen outlets: pastel peach + darker outline
INK, INK2 = "#1a1a1a", "#555555"
# one pastel hue per model family (darker "edge" shade for outlines); classical pairs / RNN pair differ by line style
MODEL_STYLE = {
    "Logistic Regression": dict(color="#8fa8d8", edge="#5b78b0", ls="-", marker="o"),
    "Linear SVM": dict(color="#8fa8d8", edge="#5b78b0", ls=(0, (3, 1.5)), marker="v"),
    "Random Forest": dict(color="#c9b08f", edge="#97795a", ls="-", marker="s"),
    "XGBoost": dict(color="#c9b08f", edge="#97795a", ls=(0, (3, 1.5)), marker="D"),
    "BiLSTM": dict(color="#72c6a8", edge="#3d9878", ls="-", marker="^"),
    "BiGRU": dict(color="#72c6a8", edge="#3d9878", ls=(0, (3, 1.5)), marker="v"),
    "TextCNN": dict(color="#f5a77f", edge="#cf7446", ls="-", marker="P"),
    "PhoBERT-large": dict(color="#e391c4", edge="#b85a95", ls="-", marker="D"),
}
ORDER = ["Logistic Regression", "Linear SVM", "Random Forest", "XGBoost", "BiGRU", "BiLSTM", "TextCNN", "XLM-R-large", "PhoBERT-large"]


def save(fig, name):
    for ext in ("png",):              # PNG only (600 dpi); paper.tex includes the .png files
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


main = pd.read_csv(EV / "main.csv")
scal = pd.read_csv(EV / "scaling.csv")
outl = pd.read_csv(EV / "by_outlet.csv")

# ------------------------------------------------------------------ Fig 15: test macro-F1 per model, both test sets
fig, ax = plt.subplots(figsize=(COL_W, 2.45))
models = [m for m in ORDER if m in set(main.model)]
y = np.arange(len(models))[::-1]
for yy, m in zip(y, models):
    r_in = main[(main.model == m) & (main.split == "test_seen")].iloc[0]
    r_out = main[(main.model == m) & (main.split == "test_unseen")].iloc[0]
    for r, c, cd, mk, dy in [(r_in, C_IN, C_IN_D, "o", 0.14), (r_out, C_OUT, C_OUT_D, "s", -0.14)]:
        if pd.notna(r.get("macro_f1_lo")):
            ax.plot([r.macro_f1_lo, r.macro_f1_hi], [yy + dy, yy + dy], color=cd, lw=0.8, zorder=2)
        ax.scatter(r.macro_f1, yy + dy, s=24, marker=mk, color=c, edgecolor=cd, linewidth=0.7, zorder=3)
SPLIT_Y = len(models) - 4 - 0.5                     # below the four classical rows
ax.axhline(SPLIT_Y, color="#cfcfcf", lw=0.5, ls=(0, (2, 2)))   # classical (bottom four rows' complement) / neural split
ax.set_yticks(y, models)
ax.tick_params(axis="y", length=0, pad=2)
ax.set_xlabel("Test macro-F1 (95% bootstrap CI)")
ax.set_xlim(0.64, 0.87)
ax.text(0.865, SPLIT_Y + 0.12, "classical", ha="right", va="bottom", fontsize=6.5, color=INK2)
ax.text(0.865, SPLIT_Y - 0.12, "neural", ha="right", va="top", fontsize=6.5, color=INK2)
ax.legend(handles=[Line2D([], [], marker="o", markerfacecolor=C_IN, markeredgecolor=C_IN_D, markeredgewidth=0.7,
                          lw=0, markersize=4.5, label="seen outlets"),
                   Line2D([], [], marker="s", markerfacecolor=C_OUT, markeredgecolor=C_OUT_D, markeredgewidth=0.7,
                          lw=0, markersize=4.5, label="unseen outlets")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
save(fig, "fig15_results")

# ------------------------------------------------------------------ Fig 16: correction scaling + full-train reference
# one row: seen / unseen outlets test, each with its own y-range; all eight ablated models in each panel.
# Hollow markers at "full": the same model trained on the 20k training set.
SCAL_STYLE = MODEL_STYLE
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.45), gridspec_kw={"wspace": 0.32})   # one column; each panel its own y-range
levels = [0, 25, 50, 75, 100]
X_FULL = 128
for ax, (split, title) in zip(axes, [("test_seen", "Seen-outlet test"), ("test_unseen", "Unseen-outlet test")]):
    for m, st in SCAL_STYLE.items():
        g = scal[(scal.model == m) & (scal.split == split)].set_index("level").reindex(levels)
        ax.plot(levels, g.macro_f1, color=st["color"], ls=st["ls"], lw=1.3, marker=st["marker"], markersize=3.2,
                markerfacecolor=st["color"], markeredgecolor=st["edge"], markeredgewidth=0.4, label=m, zorder=3)
        ref = main[(main.model == m) & (main.split == split)].macro_f1.iloc[0]
        ax.scatter(X_FULL, ref, marker=st["marker"], s=13, facecolor="white", edgecolor=st["edge"], linewidth=0.9, zorder=3)
    ax.axvline(114, color="#cfcfcf", lw=0.5)
    ax.set_xticks(levels + [X_FULL], ["0", "25", "50", "75", "100", "full"])
    ax.set_xlim(-8, X_FULL + 10)
    ax.grid(axis="y", color="#e3e3e3", lw=0.5)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=7.5, color=INK, pad=2)
axes[0].set_ylabel("Test macro-F1")
# separate, tight y-ranges: a shared axis would have to reach the unseen-outlet floor (0.636) and squash the seen panel
axes[0].set_ylim(0.72, 0.855)
axes[1].set_ylim(0.625, 0.835)
axes[1].set_yticks([0.65, 0.70, 0.75, 0.80])
fig.supxlabel("LLM errors corrected on the 6,400-headline subset (%)", fontsize=8, y=-0.04)
handles = [Line2D([], [], color=st["color"], ls=st["ls"], lw=1.3, marker=st["marker"], markersize=3.2,
                  markeredgecolor=st["edge"], markeredgewidth=0.4, label=m)
           for m, st in SCAL_STYLE.items()]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=4, fontsize=6.5,
           handlelength=2.2, columnspacing=1.0)
save(fig, "fig16_scaling")

# ------------------------------------------------------------------ Fig 17: predicted minus true clickbait rate, all models x outlets
# Diverging heatmap (pastel blue = under-predicts, white = matches the human rate, pastel coral = over-predicts),
# every cell annotated, human rate in the row label. Rows: 8 seen outlets, gap, 4 unseen outlets.
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

NAMES = {"afamily": "aFamily", "2sao": "2Sao", "eva": "Eva", "kenh14": "Kênh14", "cafef": "CafeF",
         "thanhnien": "Thanh Niên", "tuoitre": "Tuổi Trẻ", "dantri": "Dân Trí", "saostar": "SAOstar",
         "yan": "YAN", "vietnamnet": "VietNamNet", "nhandan": "Nhân Dân"}
order = ["afamily", "eva", "2sao", "kenh14", "cafef", "thanhnien", "tuoitre", "dantri",
         "saostar", "vietnamnet", "yan", "nhandan"]
SHORT = {"Logistic Regression": "LR", "Linear SVM": "SVM", "Random Forest": "RF", "XGBoost": "XGB",
         "BiGRU": "BiGRU", "BiLSTM": "BiLSTM", "TextCNN": "TextCNN", "XLM-R-large": "XLM-R", "PhoBERT-large": "PhoBERT"}
hm_models = [m for m in ORDER if m in set(outl.model)]
pred = outl.pivot_table(index="source", columns="model", values="pred_cb_rate").loc[order, hm_models] * 100
true = outl.groupby("source").true_cb_rate.first().loc[order] * 100
diff = pred.sub(true, axis=0)

LIM = 30
cmap = LinearSegmentedColormap.from_list("pastel_div", ["#6f9fd2", "#bcd5ee", "#f7f7f7", "#f5c3bc", "#de7b70"])
GAP = 0.45
fig, ax = plt.subplots(figsize=(COL_W, 2.85))
for i, src in enumerate(order):
    y0 = i + (GAP if i >= 8 else 0)
    for j, m in enumerate(hm_models):
        v = diff.loc[src, m]
        ax.add_patch(plt.Rectangle((j, y0), 1, 1, facecolor=cmap((np.clip(v, -LIM, LIM) + LIM) / (2 * LIM)),
                                   edgecolor="white", linewidth=1.0))
        ax.text(j + 0.5, y0 + 0.5, "0" if round(v) == 0 else f"{v:+.0f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.3, color=INK)
n_rows, n_cols = len(order), len(hm_models)
ax.set_xlim(0, n_cols)
ax.set_ylim(n_rows + GAP, 0)
ax.set_xticks(np.arange(n_cols) + 0.5, [SHORT[m] for m in hm_models], rotation=40, ha="left", rotation_mode="anchor")
ax.xaxis.tick_top()
ax.tick_params(axis="x", length=0, pad=1.5, labelsize=6.8)
ys = [i + (GAP if i >= 8 else 0) + 0.5 for i in range(n_rows)]
ax.set_yticks(ys, [f"{NAMES[s]} ({true[s]:.0f}%)" for s in order])
ax.tick_params(axis="y", length=0, pad=2)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(False)
ax.axvline(4, color=INK2, lw=0.8)                              # classical | neural
ax.text(-0.15, -0.12, "outlet (true clickbait rate)", ha="right", va="bottom", fontsize=6.5, color=INK2,
        fontweight="bold", clip_on=False)   # header of the row labels
ax.text(-0.15, 8 + GAP / 2, "unseen outlets", ha="right", va="center", fontsize=6.3, color=INK2, style="italic")
# colour key below the grid
cax = fig.add_axes([0.42, 0.085, 0.5, 0.018])
grad = np.linspace(-LIM, LIM, 256)[None, :]
cax.imshow(grad, aspect="auto", cmap=cmap, vmin=-LIM, vmax=LIM, extent=[-LIM, LIM, 0, 1])
cax.set_yticks([])
cax.grid(False)
cax.set_xticks([-30, -15, 0, 15, 30], ["−30", "−15", "0", "+15", "+30"])
cax.tick_params(axis="x", length=2, labelsize=6.3, pad=1)
for sp in cax.spines.values():
    sp.set_linewidth(0.4)
cax.set_xlabel("predicted − true clickbait rate (percentage points)", fontsize=6.8, labelpad=1.5)
fig.subplots_adjust(left=0.30, right=0.98, top=0.88, bottom=0.135)
save(fig, "fig17_outlets")
print("written:", sorted(p.name for p in OUT.glob("fig1[5-7]*")))
