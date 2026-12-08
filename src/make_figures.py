"""Produce all report/slide figures from results/ (run after run_experiments.py)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GRAY, LGRAY, INK, INK2 = "#8a8985", "#c9c8c3", "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": LGRAY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220)
    plt.close(fig)


S = json.load(open(os.path.join(RES, "summary.json")))
fs = pd.read_csv(os.path.join(RES, "fewshot_raw.csv"))

# ------------------------------------------------------------------ 1. data overview
d = D.load(min_session=1)
v = d.votes.merge(d.rolls[["rcid", "year"]], on="rcid")
g = v.groupby("session").agg(year=("rcid", "size"))
yr = d.rolls.groupby("session")["year"].min()
shares = v.groupby("session")["y"].value_counts(normalize=True).unstack().fillna(0)
nrc = d.rolls.groupby("session").size()
shares = shares[shares.index.isin(nrc[nrc >= 10].index)]   # skip sessions with <10 recorded votes
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax[0].bar(yr.loc[nrc.index], nrc.values, width=0.8, color=LGRAY)
for (a, b), c, lab in [((1991, 2011.9), BLUE, "train"), ((2012, 2014.9), YELLOW, "val"), ((2015, 2019.9), ORANGE, "test")]:
    m = (yr.loc[nrc.index] >= a) & (yr.loc[nrc.index] <= b)
    ax[0].bar(yr.loc[nrc.index][m], nrc.values[m], width=0.8, color=c, label=lab)
ax[0].set_title("Recorded roll calls per session"); ax[0].set_xlabel("year"); ax[0].legend(loc="upper left")
ax[1].plot(yr.loc[shares.index], shares[1], color=VIOLET, label="abstain")
ax[1].plot(yr.loc[shares.index], shares[0], color=RED, label="no")
ax[1].axvspan(1991, 2019.9, color="#f3f2ee", zorder=0)
ax[1].set_title("Share of non-'yes' votes"); ax[1].set_xlabel("year"); ax[1].legend(loc="upper right")
ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
fig.tight_layout(); save(fig, "fig_data")

# ------------------------------------------------------------------ 2. k=0 bars
k0 = pd.DataFrame(S["k0"]).T
order = k0.sort_values("macro_f1").index
fig, ax = plt.subplots(figsize=(6.6, 2.7))
cols = [BLUE if "ours" in n else LGRAY for n in order]
ax.barh(range(len(order)), k0.loc[order, "macro_f1"], color=cols, height=0.62)
for i, n in enumerate(order):
    ax.text(k0.loc[n, "macro_f1"] + 0.006, i, f"{k0.loc[n, 'macro_f1']:.3f}", va="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlim(0, max(k0["macro_f1"]) + 0.08); ax.set_xlabel("macro-F1 (test, 2015-2019)")
ax.set_title("Cold start (k = 0): text only, no observed votes"); ax.grid(axis="y", visible=False)
save(fig, "fig_k0")

# ------------------------------------------------------------------ 3. predictors vs k (random panels)
rnd = fs[fs.selector == "Random"]
agg = rnd.groupby(["predictor", "k", "seed"])[["macro_f1", "nll", "acc"]].mean().reset_index()
agg = agg.groupby(["predictor", "k"]).agg(["mean", "std"]).reset_index()
preds = [("TCIP-Mix (ours)", BLUE), ("TCIP-Gauss (ours)", AQUA), ("Panel kNN", ORANGE),
         ("Vote-alike", YELLOW), ("TCIP flat prior (no text)", MAGENTA)]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for p, c in preds:
    a = agg[agg.predictor == p]
    for j, met in enumerate(["macro_f1", "nll"]):
        mu, sd = a[(met, "mean")].values, a[(met, "std")].fillna(0).values
        ax[j].plot(a.k, mu, color=c, marker="o", ms=3.5, label=p)
        ax[j].fill_between(a.k, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
ax[0].set_title("Macro-F1 on target countries (higher = better)"); ax[0].set_xlabel("k = # observed countries (random panel)")
ax[1].set_title("Log-loss (lower = better)"); ax[1].set_xlabel("k = # observed countries (random panel)")
ax[1].set_ylim(top=min(0.8, ax[1].get_ylim()[1]))
ax[0].legend(fontsize=7, loc="lower right")
for a_ in ax: a_.set_xticks([0, 1, 3, 5, 8, 10, 15, 20])
fig.tight_layout(); save(fig, "fig_fewshot_predictors")

# ------------------------------------------------------------------ 4. selectors vs k (TCIP-Mix)
mix = fs[fs.predictor == "TCIP-Mix (ours)"]
sels = [("Adaptive BALD (ours)", BLUE), ("D-optimal static (ours)", AQUA), ("Max-entropy (heuristic)", VIOLET),
        ("Consensus (heuristic)", YELLOW), ("Random", GRAY)]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for s, c in sels:
    a = mix[mix.selector == s].groupby(["k", "seed"]).macro_f1.mean().groupby("k").agg(["mean", "std"])
    ax.plot(a.index, a["mean"], color=c, marker="o", ms=3.5, label=s, ls="--" if s == "Random" else "-")
    ax.fill_between(a.index, a["mean"] - a["std"].fillna(0), a["mean"] + a["std"].fillna(0), color=c, alpha=0.12, lw=0)
p5 = mix[mix.selector.str.startswith("P5")].macro_f1
ax.errorbar([5], [p5.mean()], yerr=[p5.std()], fmt="s", color=RED, ms=6, capsize=3, label="P5 panel (k = 5)", zorder=5)
ax.set_xlabel("k = # countries polled"); ax.set_ylabel("macro-F1 on target countries")
ax.set_title("Who should you poll? (predictor: TCIP-Mix)"); ax.set_xticks([0, 1, 3, 5, 8, 10, 15, 20]); ax.legend(fontsize=7, loc="lower right")
save(fig, "fig_selectors")

# ------------------------------------------------------------------ 5. novelty
nb = S["breakdown"]["novelty"]; nb5 = S["breakdown"]["novelty_k5"]
models0 = ["Text kNN", "Per-country logistic reg.", "TCIP-Mix (ours)"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
x = np.arange(3); w = 0.26
for i, (mname, c) in enumerate(zip(models0, [ORANGE, YELLOW, BLUE])):
    ax[0].bar(x + (i - 1) * w, [nb[mname][str(b)]["macro_f1"] for b in range(3)], w * 0.92, color=c, label=mname)
models5 = [("Panel kNN", ORANGE), ("TCIP-Mix (ours)", BLUE), ("TCIP-Mix + adaptive BALD", VIOLET)]
for i, (mname, c) in enumerate(models5):
    if mname in nb5:
        ax[1].bar(x + (i - 1) * w, [nb5[mname][str(b)]["macro_f1"] for b in range(3)], w * 0.92, color=c, label=mname)
for a, t in zip(ax, ["k = 0 (all countries)", "k = 5 polled (target countries)"]):
    a.set_xticks(x); a.set_xticklabels(["familiar", "intermediate", "novel"]); a.set_title(t)
    a.grid(axis="x", visible=False); a.legend(fontsize=6.5, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.2)
ax[0].set_ylabel("macro-F1"); ax[0].set_ylim(0.4, 1.02)
fig.tight_layout(); save(fig, "fig_novelty")

# ------------------------------------------------------------------ 6. ideal-point map
cs = np.load(os.path.join(RES, "country_space.npz"), allow_pickle=True)
U, codes = cs["U"], list(cs["codes"])
Uc = U - U.mean(0)
_, _, Vt = np.linalg.svd(Uc, full_matrices=False)
XY = Uc @ Vt[:2].T
if XY[codes.index("US"), 0] > 0:
    XY[:, 0] *= -1
if XY[codes.index("RU"), 1] < 0:
    XY[:, 1] *= -1
top = [t[0] for t in S["selections"]["D-optimal global top-15"][:8]]
show_extra = set()
show = set(["US", "IL", "RU", "CN", "GB", "FR", "IN", "BR", "CU", "IR", "KP", "SY", "JP", "DE", "CA", "AU",
            "ZA", "NG", "SA", "TR", "FM", "MH", "UA", "VE", "MX", "KR", "CH"]) | set(top)
fig, ax = plt.subplots(figsize=(5.6, 4.0))
ax.scatter(XY[:, 0], XY[:, 1], s=12, color=LGRAY, edgecolor="white", lw=0.4)
ax.scatter(XY[[codes.index(c) for c in top], 0], XY[[codes.index(c) for c in top], 1], s=40, color=BLUE,
           edgecolor="white", lw=1.2, label="top-8 D-optimal bellwethers", zorder=3)
for c in show:
    if c in codes:
        i = codes.index(c)
        ax.annotate(c, XY[i], xytext=(3, 2), textcoords="offset points", fontsize=6.5,
                    color=INK if c in top else INK2)
ax.set_xlabel("ideal-point dimension 1"); ax.set_ylabel("ideal-point dimension 2")
ax.set_title("Learned country ideal points (first 2 principal axes of u_c)"); ax.legend(fontsize=7, loc="best")
save(fig, "fig_ideal_map")

# ------------------------------------------------------------------ 7. adaptive first-pick frequency
fp = {}
for dct in S["selections"]["Adaptive BALD first pick (counts)"]:
    for k_, v_ in dct.items():
        fp[k_] = fp.get(k_, 0) + v_
fp = pd.Series(fp).sort_values(ascending=True).tail(10)
fig, ax = plt.subplots(figsize=(3.6, 2.7))
ax.barh([f"{c} ({d.country_names.get(c, c)[:18]})" for c in fp.index], fp.values, color=BLUE, height=0.6)
ax.set_xlabel("# roll calls where polled first"); ax.set_title("Adaptive BALD: first country polled")
ax.grid(axis="y", visible=False)
save(fig, "fig_firstpick")

# ------------------------------------------------------------------ 8. issue breakdown
ib = S["breakdown"]["issue"]
labels = {"issue_co": "Colonialism", "issue_di": "Arms\ncontrol", "issue_ec": "Economic\ndevelopment",
          "issue_hr": "Human\nrights", "issue_me": "Palestinian\nconflict", "issue_nu": "Nuclear\nweapons",
          "issue_none": "Untagged"}
mods = [("Text kNN", ORANGE), ("Per-country logistic reg.", YELLOW), ("TCIP-Mix (ours)", BLUE)]
fig, ax = plt.subplots(figsize=(7.2, 2.4))
x = np.arange(len(labels)); w = 0.26
for i, (mname, c) in enumerate(mods):
    ax.bar(x + (i - 1) * w, [ib[mname][k]["macro_f1"] for k in labels], w * 0.92, color=c, label=mname)
ax.set_xticks(x); ax.set_xticklabels(labels.values(), fontsize=8); ax.set_ylabel("macro-F1 (k = 0)")
ax.set_ylim(0.3, 1.0); ax.legend(fontsize=7, ncol=3, loc="upper right"); ax.grid(axis="x", visible=False)
ax.set_title("Cold-start performance by issue area")
save(fig, "fig_issue")

# ------------------------------------------------------------------ 9. pipeline diagram
fig, ax = plt.subplots(figsize=(7.4, 2.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis("off")
def box(x, y, w, h, t, c="#eef4fc", e=BLUE, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec=e, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.35)
def arr(x1, y1, x2, y2, style="-|>"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle=style, color=INK2, lw=1, shrinkA=0, shrinkB=0))
box(0.5, 25, 18, 11, "Historical roll calls\n1991-2014\nvotes + text", "#f3f2ee", GRAY)
box(24, 25, 24, 11, "Ordinal ideal-point model\n$\\eta_{cr}=a_c+[1,u_c]^\\top z_r$\n$z_r=W^\\top x_r+e_r$")
box(53.5, 25, 21, 11, "Learned memory\ncountry points $u_c$\nroll-call points $z_r$")
box(80, 25, 19.5, 11, "Bellwether polling\nD-optimal (static)\nor BALD (adaptive)", "#fdf0e9", ORANGE)
box(0.5, 2, 18, 11, "New resolution\ntext $x_*$", "#f3f2ee", GRAY)
box(24, 2, 24, 11, "Memory-augmented prior\nmixture over text-nearest\npast roll calls + $W^\\top x_*$")
box(53.5, 2, 21, 11, "Bayesian update\nLaplace/Newton per\ncomponent + re-weighting")
box(80, 2, 19.5, 11, "Forecast for every\ncountry\nP(no / abstain / yes)", "#e9f7f1", AQUA)
arr(18.5, 30.5, 24, 30.5); arr(48, 30.5, 53.5, 30.5); arr(18.5, 7.5, 24, 7.5); arr(48, 7.5, 53.5, 7.5); arr(74.5, 7.5, 80, 7.5)
arr(58, 25, 40, 13); arr(64, 25, 64, 13)
arr(74.5, 12, 84, 25, style="<|-|>")
ax.text(43.5, 19.5, "analogue\npositions", fontsize=6.3, color=INK2, ha="center")
ax.text(65.5, 19.0, "$u_c$", fontsize=6.5, color=INK2)
ax.text(81, 17.5, "poll $c^*$ /\nobserved vote", fontsize=6.3, color=INK2)
save(fig, "fig_pipeline")
print("figures written to", FIG)
