"""
How much each system changes its input.

Compares every output with its casual input, not with the reference, to check whether a system
actually rewrites or mostly fixes typos. Texts are normalized first (lowercase, no accents, no
punctuation) so that fixing a typo doesn't count as a change. The author's own sentence is
included as "reference" to show how much a full literary rewrite changes the input.

    similarity      word-level similarity to the input, 0-100 (difflib ratio on normalized words)
    unchanged       % of outputs identical to the input
    surface_only    % of outputs that differ only in accents, case or punctuation
    rewritten       % of outputs with similarity below 70

Usage:
    python -m src.evaluation.change_from_input

Writes: results/metrics/change_from_input.csv
"""

import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

from src.evaluation.evaluate_all import METRICS, SETS, SYSTEMS, load_outputs

REWRITE_BELOW = 70


def normalize(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w\s]", " ", text).split()


def measure(name, inputs, system, outputs):
    df = inputs[["id", "casual_input", "has_errors"]].merge(outputs, on="id")
    sim = [100 * SequenceMatcher(None, normalize(a), normalize(b)).ratio()
           for a, b in zip(df["casual_input"], df["output"])]
    df["similarity"] = sim
    df["unchanged"] = df["casual_input"].str.strip() == df["output"].astype(str).str.strip()
    df["surface_only"] = (df["similarity"] == 100) & ~df["unchanged"]
    rows = []
    for part, sub in [("all", df), ("with errors", df[df["has_errors"]]), ("without errors", df[~df["has_errors"]])]:
        rows.append({"set": name, "inputs": part, "system": system, "n": len(sub),
                     "similarity": round(sub["similarity"].mean(), 1),
                     "unchanged": round(100 * sub["unchanged"].mean(), 1),
                     "surface_only": round(100 * sub["surface_only"].mean(), 1),
                     "rewritten": round(100 * (sub["similarity"] < REWRITE_BELOW).mean(), 1)})
    return rows


def main():
    inputs = pd.read_csv(SETS["test"])
    rows = measure("test", inputs, "reference", inputs[["id"]].assign(output=inputs["literary"]))
    for system in SYSTEMS:
        out = load_outputs(system, "test", inputs)
        if out is not None:
            rows += measure("test", inputs, system, out)

    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "change_from_input.csv", index=False)
    print(df[df["inputs"] == "all"].drop(columns=["set", "inputs"]).to_string(index=False))


if __name__ == "__main__":
    main()
