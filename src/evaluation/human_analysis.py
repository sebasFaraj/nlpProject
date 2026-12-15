"""
Analyze the human ratings: score per system, error categories per system, agreement between
raters, and how well the automatic metrics agree with the human scores.

Reads results/human_eval/ratings.xlsx: either one tab per rater, or one "Ratings" tab, with
"<Name> category" and "<Name> score" columns for each rater. key.csv maps items to systems.

Usage (after everyone has rated; download the filled-in sheet from Drive first):
    python -m src.evaluation.human_analysis
    python -m src.evaluation.human_analysis --file path/to/ratings.xlsx

Writes to results/human_eval/: human_scores.csv (raw and per-rater z-normalized means),
                              human_scores_by_rater.csv, human_categories.csv,
                              metric_correlation.csv, agreement.txt (starts with whether each
                              rater reaches the same system ranking)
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
    key = pd.read_csv(OUT / "key.csv").dropna(subset=["systems"])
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


def repeat_consistency(path):
    """How consistent each rater is with themselves on the repeated items (second round).

    Each repeat item shows an output that the rater already scored in the first round (repeat_of).
    Returns text lines for agreement.txt; empty if key.csv has no repeats.
    """
    key = pd.read_csv(OUT / "key.csv")

    if "repeat_of" not in key.columns:
        return []

    repeats = key.dropna(subset=["repeat_of"])[["item", "repeat_of"]]
    repeats["repeat_of"] = repeats["repeat_of"].astype(int)

    if repeats.empty:
        return []

    lines = [f"Self-consistency on the {len(repeats)} repeated items (same output rated twice, blind):"]

    for name, df in pd.read_excel(path, sheet_name=None).items():
        if name == "Instructions":
            continue

        for col in [c for c in df.columns if c.endswith(" category")]:
            rater = col.removesuffix(" category")
            sheet = df[["item", col, f"{rater} score"]]
            sheet.columns = ["item", "category", "score"]

            second = repeats.merge(sheet, on="item")
            first = sheet.rename(columns={"item": "repeat_of", "category": "category_1", "score": "score_1"})
            both = second.merge(first, on="repeat_of").dropna(subset=["score", "score_1"])

            if both.empty:
                lines.append(f"  {rater}: not rated yet")
                continue

            diff = (both["score"] - both["score_1"]).abs()
            same_cat = (both["category"] == both["category_1"]).mean()
            lines.append(f"  {rater}: n={len(both)}, mean |score difference| {diff.mean():.2f}, "
                         f"within 1 point {(diff <= 1).mean():.0%}, same category {same_cat:.0%}")

    return lines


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
    if top.empty:
        return None
    return top.index[0] if len(top) == 1 or top.iloc[0] > top.iloc[1] else "no_majority"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(OUT / "ratings.xlsx"))
    args = ap.parse_args()
    ratings = load_ratings(args.file)
    # z-normalize each rater's scores (over the items they rated) so differences in how harshly
    # each person uses the 1-10 scale don't count as disagreement
    item_scores = ratings.drop_duplicates(["item", "rater"]).copy()
    item_scores["z"] = item_scores.groupby("rater")["score"].transform(lambda s: (s - s.mean()) / s.std())
    ratings = ratings.merge(item_scores[["item", "rater", "z"]], on=["item", "rater"])
    per_output = ratings.groupby(["set", "id", "system"]).agg(
        score=("score", "mean"), z=("z", "mean"), category=("category", majority)).reset_index()

    scores = []
    for (system, name), g in [((s, "all"), g) for s, g in per_output.groupby("system")] + \
                             [((s, n), g) for (s, n), g in per_output.groupby(["system", "set"])]:
        scores.append({"system": system, "set": name, "outputs": len(g), "mean_score": round(g["score"].mean(), 2),
                       "sd": round(g["score"].std(), 2), "mean_z": round(g["z"].mean(), 3),
                       "good_share": round((g["category"] == "good").mean(), 3)})
    scores = pd.DataFrame(scores).sort_values(["set", "mean_score"], ascending=[True, False])

    # does each rater, on their own, reach the same system ranking as the pooled scores?
    by_rater = ratings.groupby(["rater", "system"])["score"].mean().unstack().round(2)
    pooled = scores[scores["set"] == "all"].set_index("system")["mean_score"]
    order = list(pooled.sort_values(ascending=False).index)
    by_rater = by_rater[order]
    system_pairs = list(combinations(order, 2))  # (better, worse) by pooled score
    conclusion = ["Pooled ranking: " + " > ".join(order), "Each rater's own ranking:"]
    for rater, row in by_rater.iterrows():
        agree = sum(row[a] > row[b] for a, b in system_pairs)
        conclusion.append(f"  {rater}: {' > '.join(row.sort_values(ascending=False).index)} "
                          f"({agree}/{len(system_pairs)} system pairs in the pooled order)")
    for a, b in system_pairs:
        n = int((by_rater[a] > by_rater[b]).sum())
        if n == len(by_rater):
            conclusion.append(f"  all {n} raters: {a} > {b}")

    cats = (per_output.groupby(["system", "category"]).size().unstack(fill_value=0)
            .reindex(columns=CATEGORIES + ["no_majority"], fill_value=0))

    test = per_output[per_output["set"] == "test"]
    metrics = pd.read_csv(PER_SENTENCE)
    joined = test.merge(metrics[metrics["set"] == "test"], on=["id", "system"])
    corr = pd.DataFrame([{"metric": m, "spearman_vs_human": round(joined[m].corr(joined["score"], method="spearman"), 3),
                          "spearman_vs_human_z": round(joined[m].corr(joined["z"], method="spearman"), 3),
                          "n_outputs": joined[m].notna().sum()} for m in METRICS if joined[m].notna().any()])

    alpha = krippendorff_interval(item_scores)
    alpha_z = krippendorff_interval(item_scores.assign(score=item_scores["z"]))
    kappa = fleiss_kappa(item_scores)
    wide = item_scores.pivot(index="item", columns="rater", values="score")
    pairs = [f"  {a} vs {b}: {wide[a].corr(wide[b], method='spearman'):.3f}" for a, b in combinations(wide.columns, 2)]
    scale = [f"  {r}: mean {s.mean():.2f}, sd {s.std():.2f}" for r, s in item_scores.groupby("rater")["score"]]
    agreement = (["== Agreement on the conclusion =="] + conclusion +
                 ["", "== Item-level agreement (independent ratings, no adjudication) ==",
                  f"Raters: {', '.join(wide.columns)}", f"Items: {len(wide)}",
                  f"Krippendorff's alpha (scores, interval, raw): {alpha:.3f}",
                  f"Krippendorff's alpha (scores, interval, z-normalized per rater): {alpha_z:.3f}",
                  f"Fleiss' kappa (categories): {kappa:.3f}", "Spearman between raters (scores):"] + pairs +
                 ["How each rater used the 1-10 scale:"] + scale + [""] + repeat_consistency(args.file))

    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "human_scores.csv", index=False)
    by_rater.to_csv(OUT / "human_scores_by_rater.csv")
    cats.to_csv(OUT / "human_categories.csv")
    corr.to_csv(OUT / "metric_correlation.csv", index=False)
    (OUT / "agreement.txt").write_text("\n".join(agreement) + "\n")

    print("\n".join(agreement[:len(conclusion) + 1]))
    print("\n== Mean score per rater ==\n" + by_rater.to_string())
    print("\n== Human scores ==\n" + scores.to_string(index=False))
    print("\n== Main error category per output (majority of raters) ==\n" + cats.to_string())
    print("\n" + "\n".join(agreement[len(conclusion) + 2:]))
    print("\n== Metric vs human score (test outputs) ==\n" + corr.to_string(index=False))


if __name__ == "__main__":
    main()