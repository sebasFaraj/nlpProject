"""
Pipeline diagram for the poster's Approach panel.

Novels -> sentences -> casual rewrite + typos -> filter and split
       -> our fine-tuned models / the baselines -> evaluate

Usage:
    python -m src.evaluation.make_pipeline_diagram

Writes results/figures/pipeline.png (300 dpi) and pipeline.svg.

To change the look, edit the settings in the "EDIT HERE" part below:
the text in each box, the colors, the box size and the font sizes.
Box positions are in a 100 x 40 grid (only y 4–36 is shown) (x from left to right, y from bottom to top).

Note: AI (Claude) was used to assist in making this diagram.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("results/figures")

# ---------------------------------------------------------------- EDIT HERE

# same colors as the other poster figures
BLUE = "#257de0"     # our models
ORANGE = "#f47230"   # baselines
GRAY = "#efefef"     # data and evaluation steps
TEXT = "#191919"
TEXT2 = "#666666"
ARROW = "#9c9c9c"

TITLE = "From novels to evaluation"
SUBTITLE = "We build casual/literary pairs from published novels, fine-tune small models on them, and compare against Gemini"

FIG_WIDTH = 17       # inches
FIG_HEIGHT = 5
BOX_WIDTH = 14      # in grid units (the grid is 100 wide)
BOX_HEIGHT = 12
TITLE_SIZE = 12     # bold first line of each box
BODY_SIZE = 10      # the lines under it

# one entry per box: the bold title, the lines under it, where it sits, and its colors
STEPS = {
    "novels": {
        "title": "1. Novels",
        "body": "7 works, 5 authors\nColombia, Chile, Peru,\nArgentina, Uruguay",
        "x": 7, "y": 20, "fill": GRAY, "ink": TEXT,
    },
    "sentences": {
        "title": "2. Sentences",
        "body": "spaCy split\n8–40 words, no dialogue\n600 per work = 4,200",
        "x": 24.2, "y": 20, "fill": GRAY, "ink": TEXT,
    },
    "casual": {
        "title": "3. Casual + typos",
        "body": "GPT-5-mini rewrites\neach as casual Spanish\nscript adds typos to half",
        "x": 41.4, "y": 20, "fill": GRAY, "ink": TEXT,
    },
    "split": {
        "title": "4. Filter + split",
        "body": "drop near-copies\n3,186 pairs kept\nsplit 2,548 / 318 / 320",
        "x": 58.6, "y": 20, "fill": GRAY, "ink": TEXT,
    },
    "ours": {
        "title": "5a. Ours: fine-tune",
        "body": "mT5-base (full)\nQwen3-1.7B (LoRA)\nbest epoch by val. BLEU",
        "x": 75.8, "y": 28, "fill": BLUE, "ink": "white",
    },
    "baselines": {
        "title": "5b. Baselines",
        "body": "no training\nGemini zero/few-shot\ncopy-input",
        "x": 75.8, "y": 12, "fill": ORANGE, "ink": TEXT,
    },
    "evaluate": {
        "title": "6. Evaluate",
        "body": "BLEU, chrF, ROUGE-L,\nBERTScore (320 test)\n+ blind human ratings",
        "x": 93, "y": 20, "fill": GRAY, "ink": TEXT,
    },
}

# arrows: (from box, to box)
ARROWS = [
    ("novels", "sentences"),
    ("sentences", "casual"),
    ("casual", "split"),
    ("split", "ours"),
    ("split", "baselines"),
    ("ours", "evaluate"),
    ("baselines", "evaluate"),
]

# optional small note under an arrow, e.g. {("split", "ours"): "train + val"}
ARROW_LABELS = {}

# ---------------------------------------------------------------- END OF SETTINGS


def draw_box(ax, step):
    left = step["x"] - BOX_WIDTH / 2
    bottom = step["y"] - BOX_HEIGHT / 2

    box = FancyBboxPatch((left, bottom), BOX_WIDTH, BOX_HEIGHT, boxstyle="round,pad=0,rounding_size=1.2",
                         facecolor=step["fill"], edgecolor="none", zorder=2)
    ax.add_patch(box)

    ax.text(step["x"], step["y"] + BOX_HEIGHT / 2 - 2.2, step["title"], ha="center", va="center",
            fontsize=TITLE_SIZE, fontweight="bold", color=step["ink"], zorder=3)
    ax.text(step["x"], step["y"] - 1.6, step["body"], ha="center", va="center",
            fontsize=BODY_SIZE, color=step["ink"], linespacing=1.35, zorder=3)


def draw_arrow(ax, start, end, label):
    # leave from the right edge of one box and arrive at the left edge of the next
    x0 = start["x"] + BOX_WIDTH / 2
    x1 = end["x"] - BOX_WIDTH / 2
    y0 = start["y"]
    y1 = end["y"]

    arrow = FancyArrowPatch((x0 + 0.4, y0), (x1 - 0.4, y1), arrowstyle="-|>", mutation_scale=16,
                            color=ARROW, linewidth=2, zorder=1)
    ax.add_patch(arrow)

    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 - 1.8, label, ha="center", va="top", fontsize=9.5, color=TEXT2)


def main():
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.set_xlim(0, 100)
    ax.set_ylim(4, 36)
    ax.axis("off")

    for step in STEPS.values():
        draw_box(ax, step)

    for start, end in ARROWS:
        label = ARROW_LABELS.get((start, end))
        draw_arrow(ax, STEPS[start], STEPS[end], label)

    # title and subtitle, left-aligned like the other figures
    ax.text(0.5, 40.5, TITLE, fontsize=16, fontweight="bold", color=TEXT, va="bottom")
    ax.text(0.5, 37.6, SUBTITLE, fontsize=11, color=TEXT2, va="bottom")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "pipeline.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "pipeline.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Wrote pipeline.png and pipeline.svg to {OUT}")


if __name__ == "__main__":
    main()
