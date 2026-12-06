"""
Score every system on every input set.

Sets with a reference (test, test_abbrev): BLEU, chrF, ROUGE-L, BERTScore, output length,
Spain-only forms, and how often abbreviations are left in the output. On the test set, scores are
also split by inputs with and without added errors. On the abbreviation slice, we check each added
abbreviation separately and group them into ones the abbr-trained models saw in training and ones
they didn't. Our own sentences have no reference, so they only get length, Spain-only forms and
leftover abbreviations.

Usage:
    python -m src.evaluation.evaluate_all
    python -m src.evaluation.evaluate_all --no-bertscore

Writes: results/metrics/metrics_all.csv, metrics_by_errors.csv, metrics_by_abbrev.csv, per_sentence.csv
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import sacrebleu

from src.data.make_abbrev import ABBREVIATIONS, SEEN
from src.evaluation.evaluate import SPAIN_FORMS, rouge_l

SETS = {
    "test": Path("data/splits/test.csv"),
    "test_abbrev": Path("data/splits/test_abbrev.csv"),
    "own": Path("data/own/own_sentences.csv"),
}
SYSTEMS = ["copy", "gemini_zeroshot", "gemini_fewshot", "qwen_zeroshot", "mt5_ft", "qwen_ft", "mt5_ft_abbr", "qwen_ft_abbr"]
OUTPUTS = Path("results/outputs")
BASELINE = Path("results/baseline")
METRICS = Path("results/metrics")

# abbreviations from make_abbrev, plus ones that show up in our own sentences
TEXTING = ABBREVIATIONS | {"pq", "tb", "td", "tdvia", "qro", "cmo", "vrd", "lit", "xfa"}
LEAK = re.compile(r"\b(" + "|".join(sorted(TEXTING, key=len, reverse=True)) + r"|(?:ja){2,}j?|(?:ha){2,}h?)\b",
                  re.IGNORECASE)


def load_outputs(system, name, inputs):
    if system == "copy":
        return pd.DataFrame({"id": inputs["id"], "output": inputs["casual_input"]})
    if name == "test" and system.startswith("gemini"):
        path = BASELINE / f"baseline_{system.split('_')[1]}.csv"
    else:
        path = OUTPUTS / f"{system}__{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)[["id", "output"]]


def kept(abbr, text):
    pattern = r"(?:ja){2,}j?" if abbr == "jaja" else re.escape(abbr)
    return bool(re.search(r"\b" + pattern + r"\b", text, re.IGNORECASE))


def abbrev_rows(system, df):
    """For each abbreviation type: how many outputs still contain it, out of the inputs that had it."""
    rows = []
    for abbr in sorted(ABBREVIATIONS):
        has = df[df["abbreviations"].str.split().apply(lambda a: abbr in a)]
        if len(has):
            n_kept = sum(kept(abbr, str(o)) for o in has["output"].fillna(""))
            rows.append({"system": system, "abbreviation": abbr, "seen_in_training": abbr in SEEN,
                         "inputs": len(has), "kept_in_output": n_kept, "kept_share": round(n_kept / len(has), 3)})
    return rows


def score(df, with_ref, bertscore):
    hyps = df["output"].fillna("").astype(str).tolist()
    row = {
        "n": len(df),
        "empty": sum(not h.strip() for h in hyps),
        "avg_words": round(sum(len(h.split()) for h in hyps) / len(df), 1),
        "spain_forms": sum(bool(SPAIN_FORMS.search(h)) for h in hyps),
        "abbrev_left": round(sum(bool(LEAK.search(h)) for h in hyps) / len(df), 3),
    }
    if with_ref:
        refs = df["literary"].astype(str).tolist()
        row.update({
            "BLEU": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "chrF": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
            "ROUGE-L": round(sum(map(rouge_l, hyps, refs)) / len(df), 4),
        })
        if bertscore is not None:
            row["BERTScore"] = round(sum(bertscore) / len(bertscore), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bertscore", action="store_true")
    args = ap.parse_args()

    rows, split_rows, abbrev, per_sentence = [], [], [], []
    for name, path in SETS.items():
        if not path.exists():
            print(f"skipping set {name}: {path} not found")
            continue
        inputs = pd.read_csv(path)
        with_ref = "literary" in inputs
        for system in SYSTEMS:
            out = load_outputs(system, name, inputs)
            if out is None:
                print(f"  no outputs for {system} on {name}")
                continue
            df = inputs.merge(out, on="id", how="inner")
            hyps = df["output"].fillna("").astype(str).tolist()

            bs = None
            if with_ref and not args.no_bertscore:
                from bert_score import score as bert_score
                _, _, f1 = bert_score(hyps, df["literary"].astype(str).tolist(), lang="es", verbose=False)
                bs = f1.tolist()

            rows.append({"set": name, "system": system, **score(df, with_ref, bs)})

            if with_ref:
                for i, (sid, h, r) in enumerate(zip(df["id"], hyps, df["literary"].astype(str))):
                    per_sentence.append({
                        "set": name, "system": system, "id": sid,
                        "BLEU": round(sacrebleu.sentence_bleu(h, [r]).score, 2),
                        "chrF": round(sacrebleu.sentence_chrf(h, [r]).score, 2),
                        "ROUGE-L": round(rouge_l(h, r), 4),
                        "BERTScore": round(bs[i], 4) if bs else None,
                    })
            if name == "test":
                for has_errors, part in df.groupby("has_errors"):
                    split_rows.append({"system": system, "inputs": "with errors" if has_errors else "without errors",
                                       **score(part, True, None)})
            if name == "test_abbrev":
                abbrev += abbrev_rows(system, df)

    METRICS.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS / "metrics_all.csv", index=False)
    pd.DataFrame(split_rows).to_csv(METRICS / "metrics_by_errors.csv", index=False)
    abbrev = pd.DataFrame(abbrev)
    abbrev.to_csv(METRICS / "metrics_by_abbrev.csv", index=False)
    pd.DataFrame(per_sentence).to_csv(METRICS / "per_sentence.csv", index=False)
    for name, part in metrics.groupby("set", sort=False):
        print(f"\n== {name} ==")
        print(part.drop(columns="set").dropna(axis=1, how="all").to_string(index=False))
    if len(abbrev):
        summary = abbrev.groupby(["system", "seen_in_training"])[["inputs", "kept_in_output"]].sum()
        summary["kept_share"] = (summary["kept_in_output"] / summary["inputs"]).round(3)
        print("\n== abbreviations left in the output (test_abbrev) ==")
        print(summary.to_string())
    print(f"\nWrote {METRICS}/metrics_all.csv, metrics_by_errors.csv, metrics_by_abbrev.csv, per_sentence.csv")


if __name__ == "__main__":
    main()
