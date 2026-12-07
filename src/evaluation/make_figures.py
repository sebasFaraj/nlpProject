"""
Poster figures for the human evaluation.

1. human_vs_bleu.png: human score vs BLEU per system (the ranking flip).
2. rater_agreement.png: each rater's mean score per system, plus the pooled mean.
3. error_categories.png: majority error category of each system's 40 outputs.

Usage (after human_analysis.py):
    python -m src.evaluation.make_figures

Reads results/human_eval/*.csv and results/metrics/metrics_all.csv.
Writes PNG (300 dpi) and SVG to results/figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HUMAN = Path("results/human_eval")
OUT = Path("results/figures")

NAMES = {"gemini_fewshot": "Gemini few-shot", "gemini_zeroshot": "Gemini zero-shot", "qwen_ft": "Qwen3 fine-tuned",
         "mt5_ft": "mT5 fine-tuned", "copy": "Copy-input"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical order
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
})


def titles(ax, title, subtitle):
    ax.text(0, 1.11, title, transform=ax.transAxes, fontsize=16, fontweight="bold", color=TEXT, va="bottom")
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=11, color=TEXT2, va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def human_vs_bleu(scores):
    bleu = pd.read_csv("results/metrics/metrics_all.csv")
    bleu = bleu[bleu["set"] == "test"].set_index("system")["BLEU"]
    d = scores[scores["set"] == "all"].set_index("system")[["mean_score"]].join(bleu).loc[list(NAMES)]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.scatter(d["BLEU"], d["mean_score"], s=140, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
    offsets = {"gemini_fewshot": (-10, 10, "right"), "gemini_zeroshot": (12, -4, "left"),
               "qwen_ft": (-10, 8, "right"), "mt5_ft": (-12, -4, "right"), "copy": (12, -4, "left")}
    for s, r in d.iterrows():
        dx, dy, ha = offsets[s]
        ax.annotate(f"{NAMES[s]}\n{r['mean_score']:.2f} human · {r['BLEU']:.1f} BLEU", (r["BLEU"], r["mean_score"]),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=11, color=TEXT)
    ax.set_xlim(20, 41)
    ax.set_ylim(4, 8.3)
    ax.set_xlabel("BLEU on the 320-sentence test set (higher = closer to the author's wording)")
    ax.set_ylabel("Human score, mean of 3 raters (1–10)")
    titles(ax, "Best BLEU is not what people prefer",
           "Fine-tuned Qwen3 has the highest BLEU; both Gemini systems get the highest human scores")
    save(fig, "human_vs_bleu")


def rater_agreement(scores):
    by_rater = pd.read_csv(HUMAN / "human_scores_by_rater.csv", index_col="rater")
    pooled = scores[scores["set"] == "all"].set_index("system")["mean_score"]
    order = list(pooled.sort_values().index)  # best on top

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.grid(True, axis="x", color=GRID, linewidth=1, zorder=0)
    for y, s in enumerate(order):
        vals = by_rater[s]
        ax.plot([vals.min(), vals.max()], [y, y], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
        ax.plot([pooled[s]] * 2, [y - 0.28, y + 0.28], color=TEXT, linewidth=2.5, zorder=2)
    for i, rater in enumerate(by_rater.index):
        offset = (i - (len(by_rater) - 1) / 2) * 0.14
        ax.scatter(by_rater.loc[rater, order], [y + offset for y in range(len(order))], s=130, color=SERIES[i], edgecolor="white",
                   linewidth=2, zorder=3, label=rater)
    ax.plot([], [], color=TEXT, linewidth=2.5, label="All raters (mean)")
    ax.set_yticks(range(len(order)), [NAMES[s] for s in order])
    ax.set_xlim(3, 9)
    ax.set_xlabel("Mean human score (1–10)")
    titles(ax, "All three raters rank the systems the same way",
           "Every rater scores both Gemini systems above Qwen3, and Qwen3 above mT5 and copy-input")
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "rater_agreement")


def error_categories(scores):
    cats = pd.read_csv(HUMAN / "human_categories.csv", index_col="system")
    cats = cats.loc[:, cats.sum() > 0]
    labels = {"good": "Good", "over_embellishment": "Over-embellishment", "register_collapse": "Register collapse",
              "meaning_drift": "Meaning drift", "missed_error": "Missed error", "no_majority": "No majority"}
    cols = [c for c in labels if c in cats.columns]
    colors = dict(zip([c for c in cols if c != "no_majority"], SERIES), no_majority="#c8c8c8")
    pooled = scores[scores["set"] == "all"].set_index("system")["mean_score"]
    order = list(pooled.sort_values().index)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for y, s in enumerate(order):
        left = 0
        for c in cols:
            n = cats.loc[s, c]
            if n == 0:
                continue
            ax.barh(y, n - 0.15, left=left, height=0.62, color=colors[c], zorder=2)  # 0.15 ≈ the 2px surface gap
            if n >= 3:
                ink = "white" if c == "good" else TEXT
                ax.text(left + (n - 0.15) / 2, y, str(n), ha="center", va="center", fontsize=11, color=ink)
            left += n
    ax.set_yticks(range(len(order)), [NAMES[s] for s in order])
    ax.set_xlim(0, 40)
    ax.set_xlabel("Outputs (40 per system), by the error category most raters chose")
    titles(ax, "What goes wrong, by system",
           "Copy-input keeps the typos, mT5 changes the meaning, Gemini zero-shot over-embellishes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in cols]
    ax.legend(handles, [labels[c] for c in cols], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(cols),
              frameon=False, fontsize=11, handlelength=1, columnspacing=1.2)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
    save(fig, "error_categories")


def main():
    scores = pd.read_csv(HUMAN / "human_scores.csv")
    human_vs_bleu(scores)
    rater_agreement(scores)
    error_categories(scores)
    print(f"Wrote 3 figures (PNG + SVG) to {OUT}")


if __name__ == "__main__":
    main()
