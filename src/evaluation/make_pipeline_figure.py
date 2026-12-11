"""
Pipeline figure for the report: one ACL column, black and white, read top to bottom.

Usage:
    python -m src.evaluation.make_pipeline_figure

Writes results/figures/pipeline_report.pdf (for LaTeX) and pipeline_report.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("results/figures")
WIDTH = 3.15  # inches, one ACL column

STEPS = [
    ("Novels", "7 works by 5 South American authors"),
    ("Sentences", "narration only, 8–40 words, 600 per work (4,200)"),
    ("Casual inputs", "GPT-5-mini rewrite; scripted typos on half"),
    ("Filter and split", "3,186 pairs: 2,548 train / 318 val / 320 test"),
]
BRANCHES = [
    ("Fine-tuned", "mT5-base (full)\nQwen3-1.7B (LoRA)\nbest epoch by val. BLEU"),
    ("Baselines", "copy-input\nGemini zero-/5-shot\nprompted Qwen3"),
]
LAST = ("Evaluation (test set)", "BLEU, chrF, ROUGE-L, BERTScore\nblind human ratings (40 sentences)")


def box(ax, x, top, w, h, title, body):
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="white", ec="black", lw=0.6))
    ax.text(x + w / 2, top - 0.07, title, ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax.text(x + w / 2, top - 0.21, body, ha="center", va="top", fontsize=6.5, linespacing=1.2)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6, lw=0.6, color="black",
                                 shrinkA=0, shrinkB=0))


def main():
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["TeX Gyre Termes", "Liberation Serif", "Times New Roman", "DejaVu Serif"]

    gap, h_step, h_branch, h_last = 0.13, 0.36, 0.60, 0.48
    height = 0.04 + len(STEPS) * h_step + (len(STEPS) + 1) * gap + h_branch + h_last + 0.04
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")

    x, w, mid = 0.03, WIDTH - 0.06, WIDTH / 2
    top = height - 0.04
    for i, (title, body) in enumerate(STEPS):
        box(ax, x, top, w, h_step, title, body)
        top -= h_step
        if i < len(STEPS) - 1:
            arrow(ax, (mid, top), (mid, top - gap))
        top -= gap

    bw = (w - 0.08) / 2
    for j, (title, body) in enumerate(BRANCHES):
        bx = x + j * (bw + 0.08)
        box(ax, bx, top, bw, h_branch, title, body)
        arrow(ax, (mid, top + gap), (bx + bw / 2, top))
        arrow(ax, (bx + bw / 2, top - h_branch), (mid, top - h_branch - gap))
    top -= h_branch + gap
    box(ax, x, top, w, h_last, *LAST)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"pipeline_report.{ext}", dpi=300)
    print(f"Wrote {OUT}/pipeline_report.pdf and .png")


if __name__ == "__main__":
    main()
