"""
Texting abbreviations (q, xq, tmb, x, bn, pa, nd, porfa, finde, jaja) for two uses:

1. Test slice: the test pairs with abbreviations added to the casual inputs. Each matching word is
   replaced with probability 0.8 and "jaja" is added with probability 0.3 (seed 42). Only inputs
   that changed are kept. Each row is marked if it has an abbreviation the training copies never use.
2. Training copies (--train): abbreviated copies of the training inputs, using only the SEEN
   abbreviations, with lighter replacement (probability 0.5, seed 43), added to the original
   training pairs. The literary targets stay the same.

Usage:
    python -m src.data.make_abbrev
    python -m src.data.make_abbrev --train

Writes: data/splits/test_abbrev.csv and results/data/abbrev_stats.txt,
        or data/splits/train_abbrev.csv and results/data/train_abbrev_stats.txt
"""

import argparse
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

P_REPLACE_TEST = 0.8
P_REPLACE_TRAIN = 0.5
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
ABBREVIATIONS = {a for _, a in RULES} | {"jaja"}
SEEN = {"q", "x", "pa", "jaja"}  # the only ones used in the training copies
UNSEEN = ABBREVIATIONS - SEEN


def make_pattern(rules):
    return re.compile(r"\b(" + "|".join(re.escape(w) for w, _ in rules) + r")\b", re.IGNORECASE)


def abbreviate(text, rng, rules, p_replace):
    lookup = {w: a for w, a in rules}
    used = []

    def swap(m):
        if rng.random() < p_replace:
            abbr = lookup[m.group(0).lower()]
            used.append(abbr)
            return abbr
        return m.group(0)

    out = make_pattern(rules).sub(swap, text)
    if rng.random() < P_JAJA:
        out = out.rstrip(".") + " jaja"
        used.append("jaja")
    return out, used


def abbreviate_all(df, rules, seed, p_replace):
    rng = random.Random(seed)
    rows, counts = [], Counter()
    for r in df.to_dict("records"):
        new, used = abbreviate(r["casual_input"], rng, rules, p_replace)
        if used and any(u != "jaja" for u in used):
            rows.append({**r, "casual_input": new, "abbreviations": " ".join(used)})
            counts.update(used)
    return pd.DataFrame(rows), counts


def write_stats(path, lines, counts, n):
    lines += [f"Abbreviations per changed input: {sum(counts.values()) / n:.2f}", "", "Counts:"]
    lines += [f"  {a}: {c}" for a, c in counts.most_common()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def make_test():
    test = pd.read_csv("data/splits/test.csv")
    out, counts = abbreviate_all(test, RULES, seed=42, p_replace=P_REPLACE_TEST)
    out["has_unseen"] = out["abbreviations"].str.split().apply(lambda a: any(x in UNSEEN for x in a))
    out.to_csv("data/splits/test_abbrev.csv", index=False)
    write_stats(Path("results/data/abbrev_stats.txt"),
                [f"Test pairs: {len(test)}", f"With at least one abbreviation (kept): {len(out)}",
                 f"With an abbreviation unseen in training: {out['has_unseen'].sum()}"], counts, len(out))


def make_train():
    train = pd.read_csv("data/splits/train.csv")
    seen_rules = [(w, a) for w, a in RULES if a in SEEN]
    copies, counts = abbreviate_all(train, seen_rules, seed=43, p_replace=P_REPLACE_TRAIN)
    copies["id"] = copies["id"] + "_abbr"
    out = pd.concat([train, copies], ignore_index=True)
    out.to_csv("data/splits/train_abbrev.csv", index=False)
    write_stats(Path("results/data/train_abbrev_stats.txt"),
                [f"Training pairs: {len(train)}", f"Abbreviated copies added: {len(copies)}",
                 f"Total: {len(out)}", f"Abbreviations used: {', '.join(sorted(SEEN))}"], counts, len(copies))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="make the augmented training set instead")
    args = ap.parse_args()
    make_train() if args.train else make_test()


if __name__ == "__main__":
    main()