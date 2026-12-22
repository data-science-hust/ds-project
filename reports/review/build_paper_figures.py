"""Render the EDA figures of the IEEE paper (paper.tex, Section IV-C) in print style.

Outputs report_latex/figures/fig1{1,2,3,4}_*.png: serif text at the paper's
font size, IEEE column widths, no titles (the LaTeX caption carries them), recessive
grids, and a pastel palette shared with the results figures (build_results_figures.py):
pastel fills with a darker outline of the same hue, so shapes stay crisp in print
(clickbait = coral, non-clickbait = blue; seen / unseen outlets = sage / hatched peach).

Run from the repository root:  python reports/review/build_paper_figures.py
The data loading and cue/tokenizer definitions are reused from build_report_figures.py.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report_figures as base  # noqa: E402  (loads `gold`, CUES, tokenize, outlet lists)

ROOT = base.ROOT
OUT = ROOT / "report_latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# IEEE two-column geometry (inches) and type size
COL_W, PAGE_W = 3.5, 7.16
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#1a1a1a",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "x",
    "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.5,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# Pastel colour roles: fill + darker shade of the same hue for outlines / thin lines; text stays in text inks
C_NON, C_NON_D = "#a6c8e8", "#5b8db8"       # non-clickbait: pastel blue
C_CB, C_CB_D = "#f4a6a0", "#c9605a"         # clickbait: pastel coral
C_IN, C_IN_D = "#a8d5ba", "#4f9a6c"         # seen outlets: pastel sage (same as fig15/17)
C_OUT, C_OUT_D = "#f9d3a5", "#d08a45"       # unseen outlets: pastel peach, hatched
C_CAT, C_CAT_D = "#c9b8e3", "#8a73b8"       # categories: pastel lavender
EDGE_W = 0          # flat pastel bars, no outlines (cleaner in print)
INK, INK2 = "#1a1a1a", "#555555"

CATEGORY_EN = {
    "Tử vi - Phong thủy": "Horoscope", "Đời sống - Gia đình": "Life & family", "Sức khỏe": "Health",
    "Làm đẹp - Thời trang": "Beauty & fashion", "Du lịch - Ẩm thực": "Travel & food",
    "Giải trí - Văn hóa": "Entertainment", "Giáo dục": "Education", "Công nghệ - Khoa học": "Science & tech",
    "Khác": "Other", "Kinh tế - Tài chính": "Business & finance", "Thể thao": "Sports", "Thế giới": "World",
    "Xe": "Automotive", "Thời sự - Xã hội": "Current affairs", "Bất động sản": "Real estate", "Pháp luật": "Law",
}
CUE_EN = {
    "digit": "digit",
    "colon ( : )": "colon (:)",
    "quotation marks": "quotation marks",
    "wh-word (gì/ai/sao/nào)": "wh-word (gì/ai/sao/nào)",
    "question mark ( ? )": "question mark (?)",
    "demonstrative (này/đó/ấy)": "demonstrative (này/đó/ấy)",
    "emotion/surprise word": "emotion/surprise word",
    "reveal word (hé lộ/tiết lộ/sự thật)": "reveal word (hé lộ/tiết lộ)",
    "reader address (bạn)": "reader address (bạn)",
    "exclamation ( ! )": "exclamation mark (!)",
    "ellipsis ( … / ... )": "ellipsis (…)",
}


def save(fig, stem):
    for ext in ("png",):              # PNG only (600 dpi); paper.tex includes the .png files
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)


def bar_ends(ax, ys, vals, fmt, pad):
    for y, v in zip(ys, vals):
        ax.text(v + pad, y, fmt(v), va="center", ha="left", fontsize=6.5, color=INK2)


g = base.gold.copy()
g["chars"] = g.title.str.len()
g["words"] = g.title.str.split().str.len()

# ------------------------------------------------------------------ Fig 11: prevalence by outlet and category
sr = g.groupby("source").y.agg(["sum", "size"])
sr["rate"] = sr["sum"] / sr["size"] * 100
sr = sr.sort_values("rate")
cr = g.groupby("category").y.agg(["sum", "size"])
cr["rate"] = cr["sum"] / cr["size"] * 100
cr = cr.sort_values("rate")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(PAGE_W, 2.55), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.55})
# outlets in two blocks (seen on top, unseen below, each sorted by rate) instead of hatching: flat pastel fills, no outlines
unseen = sr[[s in base.UNSEEN for s in sr.index]]
seen = sr[[s not in base.UNSEEN for s in sr.index]]
GAP = 0.9
y_un = np.arange(len(unseen), dtype=float)
y_se = np.arange(len(seen), dtype=float) + len(unseen) + GAP
for yy, part, col in [(y_un, unseen, C_OUT), (y_se, seen, C_IN)]:
    a1.barh(yy, part.rate, height=0.62, color=col, linewidth=0)
    bar_ends(a1, yy, part.rate, lambda v: f"{v:.0f}%", 1.2)
a1.set_yticks(np.r_[y_un, y_se], [base.OUTLET[s] for s in list(unseen.index) + list(seen.index)])
div = len(unseen) - 0.5 + GAP / 2
a1.axhline(div, color="#cfcfcf", lw=0.5, ls=(0, (2, 2)))
a1.text(79, div + 0.12, "seen outlets", ha="right", va="bottom", fontsize=6.5, color=INK2, style="italic")
a1.text(79, div - 0.12, "unseen outlets", ha="right", va="top", fontsize=6.5, color=INK2, style="italic")
a1.set_ylim(-0.6, y_se[-1] + 0.6)
a1.set_xlim(0, 80)
a1.set_xlabel("Clickbait in human labels (%)")
a1.set_title("(a) Outlet", loc="left", fontsize=8, color=INK)

yc = np.arange(len(cr))
a2.barh(yc, cr.rate, height=0.62, color=C_CAT, linewidth=0)
a2.set_yticks(yc, [f"{CATEGORY_EN.get(c, c)} ({n:,})" for c, n in zip(cr.index, cr["size"])])
bar_ends(a2, yc, cr.rate, lambda v: f"{v:.0f}%", 1.2)
a2.set_xlim(0, 110)
a2.set_xlabel("Clickbait in human labels (%)")
a2.set_title("(b) Category (number of headlines)", loc="left", fontsize=8, color=INK)
for a in (a1, a2):
    a.tick_params(axis="y", length=0, pad=2)
save(fig, "fig11_eda_prevalence")

# ------------------------------------------------------------------ Fig 12: headline length
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.45), gridspec_kw={"wspace": 0.32})
specs = [(axes[0], "words", np.arange(2, 46, 1), "Length (syllables)"),
         (axes[1], "chars", np.arange(10, 205, 5), "Length (characters)")]
for ax, col, bins, xl in specs:
    v0, v1 = g.loc[g.y == 0, col], g.loc[g.y == 1, col]
    # non-clickbait: pastel blue area; clickbait: coral outline over a translucent coral fill
    ax.hist(v0, bins=bins, density=True, histtype="stepfilled", color=C_NON, alpha=0.75, linewidth=0)
    ax.hist(v1, bins=bins, density=True, histtype="stepfilled", color=C_CB, alpha=0.40, linewidth=0)
    ax.hist(v1, bins=bins, density=True, histtype="step", color=C_CB_D, linewidth=0.9)
    ax.axvline(v0.mean(), color=C_NON_D, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.axvline(v1.mean(), color=C_CB_D, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.set_xlabel(xl)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
axes[0].set_ylabel("Density")
axes[0].set_xlim(0, 45)
axes[1].set_xlim(0, 200)
fig.legend(handles=[Patch(facecolor=to_rgba(C_NON, 0.75), linewidth=0, label="non-clickbait"),
                    Patch(facecolor=to_rgba(C_CB, 0.40), edgecolor=C_CB_D, linewidth=0.9, label="clickbait")],
           loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, frameon=False)
save(fig, "fig12_eda_length")

# ------------------------------------------------------------------ Fig 13: surface cues
rows = []
for name, pat in base.CUES.items():
    has = g.title.str.contains(pat, regex=True)
    rows.append(dict(cue=CUE_EN.get(name, name), cb=has[g.y == 1].mean() * 100, non=has[g.y == 0].mean() * 100))
cue = pd.DataFrame(rows).sort_values("cb")
fig, ax = plt.subplots(figsize=(COL_W, 2.45))
yy = np.arange(len(cue))
h = 0.36
ax.barh(yy + h / 2 + 0.01, cue.non, h, color=C_NON, edgecolor=C_NON_D, linewidth=EDGE_W, label="non-clickbait")
ax.barh(yy - h / 2 - 0.01, cue.cb, h, color=C_CB, edgecolor=C_CB_D, linewidth=EDGE_W, label="clickbait")
ax.set_yticks(yy, cue.cue)
ax.tick_params(axis="y", length=0, pad=2)
ax.set_xlabel("Headlines containing the cue (%)")
ax.set_xlim(0, 58)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="lower right")
save(fig, "fig13_eda_cues")

# ------------------------------------------------------------------ Fig 14: weighted log-odds (Monroe et al., 2008)
def grams(t):
    w = base.tokenize(t)
    return w + [" ".join(p) for p in zip(w, w[1:])]


c1, c0 = Counter(), Counter()
for t, y in zip(g.title, g.y):
    (c1 if y == 1 else c0).update(set(grams(t)))
prior = c1 + c0
n1, n0, a = sum(c1.values()), sum(c0.values()), sum(prior.values())
scores = {}
for w, cnt in prior.items():
    if cnt < 15:
        continue
    aw = prior[w] / a * 1000
    l1 = math.log((c1[w] + aw) / (n1 + 1000 - c1[w] - aw))
    l0 = math.log((c0[w] + aw) / (n0 + 1000 - c0[w] - aw))
    scores[w] = (l1 - l0) / math.sqrt(1 / (c1[w] + aw) + 1 / (c0[w] + aw))
sc = pd.Series(scores).sort_values()
top = pd.concat([sc.head(15), sc.tail(15)])

fig, ax = plt.subplots(figsize=(COL_W, 3.6))
yy = np.arange(len(top))
ax.barh(yy, top.values, height=0.75, color=[C_NON if v < 0 else C_CB for v in top.values],
        edgecolor=[C_NON_D if v < 0 else C_CB_D for v in top.values], linewidth=EDGE_W)
ax.set_yticks(yy, top.index)  # same layout as the report version: n-grams on the y axis
ax.tick_params(axis="y", length=0, pad=2, labelsize=7)
ax.set_ylim(-0.7, len(top) - 0.3)
ax.axvline(0, color="#333333", linewidth=0.6)
ax.set_xlabel("Weighted log-odds $z$-score (← non-clickbait | clickbait →)")
save(fig, "fig14_eda_logodds")

print("written:", sorted(p.name for p in OUT.iterdir()))
