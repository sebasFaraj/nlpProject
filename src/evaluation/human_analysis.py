"""
Analyze the human ratings: score per system, error categories per system, agreement between
raters, and how well the automatic metrics agree with the human scores.

Reads results/human_eval/ratings.xlsx: either one tab per rater, or one "Ratings" tab, with
"<Name> category" and "<Name> score" columns for each rater. key.csv maps items to systems.

Usage (after everyone has rated; download the filled-in sheet from Drive first):
    python -m src.evaluation.human_analysis
    python -m src.evaluation.human_analysis --file path/to/ratings.xlsx

Writes to results/human_eval/: human_scores.csv, human_categories.csv, metric_correlation.csv,
                              agreement.txt
"""

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.evaluation.make_rating_sheet import CATEGORIES

OUT = Path("results/human_eval")
PER_SENTENCE = Path("results/metrics/per_sentence.csv")
METRICS = ["BLEU", "chrF", "ROUGE-L", "BERTScore"]


def load_ratings(path):
    key = pd.read_csv(OUT / "key.csv")
    frames = []
    for name, df in pd.read_excel(path, sheet_name=None).items():
        if name == "Instructions":
            continue
        for col in [c for c in df.columns if c.endswith(" category")]:
            rater = col.removesuffix(" category")
            part = df[["item", col, f"{rater} score"]].copy()
            part.columns = ["item", "category", "score"]
            part["rater"] = rater
            missing = part[["category", "score"]].isna().any(axis=1).sum()
            if missing:
                print(f"warning: {rater} has {missing} unrated rows")
            frames.append(part)
    if not frames:
        raise SystemExit(f"No rater columns found in {path}")
    ratings = pd.concat(frames).merge(key, on="item")
    # an item shown once for several systems with identical outputs counts for each of them
    ratings["system"] = ratings["systems"].str.split()
    return ratings.explode("system").drop(columns="systems")


def krippendorff_interval(df):
    """Krippendorff's alpha for interval data. df: one row per (item, rater) with a score."""
    groups = [g.dropna().tolist() for _, g in df.groupby("item")["score"]]
    groups = [g for g in groups if len(g) > 1]
    values = [v for g in groups for v in g]
    n = len(values)
    d_o = sum(sum((a - b) ** 2 for a in g for b in g) / (len(g) - 1) for g in groups) / n
    d_e = sum((a - b) ** 2 for a in values for b in values) / (n * (n - 1))
    return 1 - d_o / d_e


def fleiss_kappa(df):
    """Fleiss' kappa for the categories, on items every rater labeled."""
    counts = df.dropna(subset=["category"]).pivot_table(index="item", columns="category", values="rater",
                                                         aggfunc="count", fill_value=0)
    counts = counts[counts.sum(axis=1) == counts.sum(axis=1).max()]
    m = counts.sum(axis=1).iloc[0]
    p_i = ((counts ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_j = counts.sum() / counts.values.sum()
    p_e = (p_j ** 2).sum()
    return (p_i.mean() - p_e) / (1 - p_e)


def majority(labels):
    top = labels.value_counts()
    return top.index[0] if len(top) == 1 or top.iloc[0] > top.iloc[1] else "no_majority"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(OUT / "ratings.xlsx"))
    args = ap.parse_args()
    ratings = load_ratings(args.file)
    per_output = ratings.groupby(["set", "id", "system"]).agg(
        score=("score", "mean"), category=("category", majority)).reset_index()

    scores = []
    for (system, name), g in [((s, "all"), g) for s, g in per_output.groupby("system")] + \
                             [((s, n), g) for (s, n), g in per_output.groupby(["system", "set"])]:
        scores.append({"system": system, "set": name, "outputs": len(g), "mean_score": round(g["score"].mean(), 2),
                       "sd": round(g["score"].std(), 2), "good_share": round((g["category"] == "good").mean(), 3)})
    scores = pd.DataFrame(scores).sort_values(["set", "mean_score"], ascending=[True, False])

    cats = (per_output.groupby(["system", "category"]).size().unstack(fill_value=0)
            .reindex(columns=CATEGORIES + ["no_majority"], fill_value=0))

    test = per_output[per_output["set"] == "test"]
    metrics = pd.read_csv(PER_SENTENCE)
    joined = test.merge(metrics[metrics["set"] == "test"], on=["id", "system"])
    corr = pd.DataFrame([{"metric": m, "spearman_vs_human": round(joined[m].corr(joined["score"], method="spearman"), 3),
                          "n_outputs": joined[m].notna().sum()} for m in METRICS if joined[m].notna().any()])

    item_scores = ratings.drop_duplicates(["item", "rater"])
    alpha = krippendorff_interval(item_scores)
    kappa = fleiss_kappa(item_scores)
    wide = item_scores.pivot(index="item", columns="rater", values="score")
    pairs = [f"  {a} vs {b}: {wide[a].corr(wide[b], method='spearman'):.3f}" for a, b in combinations(wide.columns, 2)]
    agreement = [f"Raters: {', '.join(wide.columns)}", f"Items: {len(wide)}",
                 f"Krippendorff's alpha (scores, interval): {alpha:.3f}",
                 f"Fleiss' kappa (categories): {kappa:.3f}", "Spearman between raters (scores):"] + pairs

    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "human_scores.csv", index=False)
    cats.to_csv(OUT / "human_categories.csv")
    corr.to_csv(OUT / "metric_correlation.csv", index=False)
    (OUT / "agreement.txt").write_text("\n".join(agreement) + "\n")

    print("== Human scores ==\n" + scores.to_string(index=False))
    print("\n== Main error category per output (majority of raters) ==\n" + cats.to_string())
    print("\n== Agreement ==\n" + "\n".join(agreement))
    print("\n== Metric vs human score (test outputs) ==\n" + corr.to_string(index=False))


if __name__ == "__main__":
    main()