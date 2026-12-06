"""
Make an abbreviation version of the test set: the same pairs, with texting abbreviations added to
the casual inputs (q, xq, tmb, x, bn, pa, nd, porfa, finde) and "jaja" added at the end of some.
The training data has none of these, so this tests how the models handle them.

Each matching word is replaced with probability 0.8, and "jaja" is added with probability 0.3
(seed 42). Only inputs that changed are kept.

Usage:
    python -m src.data.make_abbrev

Writes: data/splits/test_abbrev.csv, results/data/abbrev_stats.txt
"""

import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

TEST = Path("data/splits/test.csv")
OUT = Path("data/splits/test_abbrev.csv")
STATS = Path("results/data/abbrev_stats.txt")
SEED = 42
P_REPLACE = 0.8
P_JAJA = 0.3

# longest phrases first, so "porque" is not read as "por" + "que"
RULES = [
    ("fin de semana", "finde"),
    ("por favor", "porfa"),
    ("por qué", "xq"),
    ("porque", "xq"),
    ("también", "tmb"),
    ("tambien", "tmb"),
    ("que", "q"),
    ("por", "x"),
    ("bien", "bn"),
    ("para", "pa"),
    ("nada", "nd"),
]
ABBREVIATIONS = {"q", "xq", "tmb", "x", "bn", "pa", "nd", "porfa", "finde", "jaja"}
PATTERN = re.compile(r"\b(" + "|".join(re.escape(w) for w, _ in RULES) + r")\b", re.IGNORECASE)
LOOKUP = {w: a for w, a in RULES}


def abbreviate(text, rng):
    used = []

    def swap(m):
        if rng.random() < P_REPLACE:
            abbr = LOOKUP[m.group(0).lower()]
            used.append(abbr)
            return abbr
        return m.group(0)

    out = PATTERN.sub(swap, text)
    if rng.random() < P_JAJA:
        out = out.rstrip(".") + " jaja"
        used.append("jaja")
    return out, used


def main():
    rng = random.Random(SEED)
    test = pd.read_csv(TEST)
    rows, counts = [], Counter()
    for r in test.to_dict("records"):
        new, used = abbreviate(r["casual_input"], rng)
        if used and any(u != "jaja" for u in used):
            rows.append({**r, "casual_input": new, "abbreviations": " ".join(used)})
            counts.update(used)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    lines = [f"Test pairs: {len(test)}", f"With at least one abbreviation (kept): {len(out)}",
             f"Abbreviations per input: {sum(counts.values()) / len(out):.2f}", "", "Counts:"]
    lines += [f"  {a}: {n}" for a, n in counts.most_common()]
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    for r in out.head(3).itertuples():
        print(f"\n  {r.casual_input}")


if __name__ == "__main__":
    main()
