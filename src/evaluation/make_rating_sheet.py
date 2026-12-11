"""
Build the blind human-evaluation sheet.

Items: the 30 test sentences from error_analysis.py plus 10 of our own sentences, each
rewritten by every system. Items are shuffled and system names are hidden. When two systems give
exactly the same output for a sentence, it is shown once and the rating counts for both.

Each rater gives every item one error category and an overall score from 1 to 10, in their own
two columns of one shared sheet.

A system can be added after rating has started with --add. Its outputs for the same sentences
are appended to the bottom of each rater's tab, mixed with already-rated items repeated so the
new block stays blind. Outputs identical to an item already in the sheet reuse that item's rating.
In key.csv, repeats have no systems and point to the original item in repeat_of.

Usage (after predict.py has written the fine-tuned outputs):
    python -m src.evaluation.make_rating_sheet --raters martin sebastian vera
    python -m src.evaluation.make_rating_sheet --add qwen_zeroshot

Writes: results/human_eval/ratings.xlsx and results/human_eval/key.csv
        (which system wrote each item; don't open it until everyone has finished rating)
"""

import argparse
import random
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src.evaluation.evaluate_all import SETS, load_outputs

OUT = Path("results/human_eval")
SYSTEMS = ["copy", "gemini_zeroshot", "gemini_fewshot", "mt5_ft", "qwen_ft"]
CATEGORIES = ["good", "over_embellishment", "register_collapse", "regional_flattening", "meaning_drift",
              "missed_error"]
N_OWN = 10
N_REPEATS = 20
SEED = 42
ADD_SEED = 7

INSTRUCTIONS = [
    ("Task", "Each row is a casual Spanish message and a rewrite of it. The rewrite should read like South "
             "American literary prose, keep the meaning, and fix any typos or texting abbreviations."),
    ("How", "Read the input, then the output. In YOUR two columns, pick ONE category (the main problem, or "
            "good) and give an overall score from 1 to 10. Notes are optional. Hide the other raters' columns "
            "while you rate (right-click the column > Hide), don't look up which system wrote what, and "
            "don't discuss ratings with the others until everyone is done."),
    ("good", "Literary, faithful to the input, correct Spanish."),
    ("over_embellishment", "Adds rare words, flourishes or details that the input doesn't have."),
    ("register_collapse", "Barely changes the input; still sounds casual."),
    ("regional_flattening", "Uses Spain-only wording (vosotros, marchar, coger...) instead of South American Spanish."),
    ("meaning_drift", "Changes what happened, who did it, or the tone of the message."),
    ("missed_error", "Leaves a typo, missing accent or abbreviation (q, xq, jaja...) unfixed."),
    ("Score 1-3", "Unusable: wrong meaning, broken Spanish, or not a rewrite at all."),
    ("Score 4-6", "Understandable and mostly faithful, but casual, awkward or overdone."),
    ("Score 7-8", "Good literary rewrite with small problems."),
    ("Score 9-10", "Reads like a published South American author and keeps the meaning exactly."),
]


def pick_sentences():
    test = pd.read_csv(SETS["test"])
    analyzed = pd.read_csv("results/error_analysis/error_analysis.csv")["id"]
    test = test[test["id"].isin(analyzed)]
    own = pd.read_csv(SETS["own"]).sample(n=N_OWN, random_state=SEED)
    return [("test", test), ("own", own)]


def build_items():
    items = {}
    for name, inputs in pick_sentences():
        for system in SYSTEMS:
            out = load_outputs(system, name, inputs)
            if out is None:
                raise SystemExit(f"Missing outputs for {system} on {name}. Run predict.py first.")
            df = inputs[["id", "casual_input"]].merge(out, on="id")
            for r in df.itertuples():
                key = (name, r.id, str(r.output).strip())
                items.setdefault(key, {"set": name, "id": r.id, "input": r.casual_input,
                                       "output": str(r.output).strip(), "systems": []})
                items[key]["systems"].append(system)
    items = list(items.values())
    random.Random(SEED).shuffle(items)
    for i, it in enumerate(items, 1):
        it["item"] = i
    return items


def write_sheet(path, items, raters):
    wb = Workbook()
    ws = wb.active
    ws.title = "Ratings"
    header = ["item", "input", "output"]
    for r in raters:
        header += [f"{r} category", f"{r} score"]
    ws.append(header + ["notes"])
    for it in items:
        ws.append([it["item"], it["input"], it["output"]] + [None] * (2 * len(raters) + 1))
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    widths = [6, 55, 55] + [20, 8] * len(raters) + [30]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for row in ws.iter_rows(min_row=2, max_col=3):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    last = len(items) + 1
    cat = DataValidation(type="list", formula1='"' + ",".join(CATEGORIES) + '"', allow_blank=True)
    score = DataValidation(type="whole", operator="between", formula1="1", formula2="10", allow_blank=True)
    ws.add_data_validation(cat)
    ws.add_data_validation(score)
    for i in range(len(raters)):
        cat_col, score_col = get_column_letter(4 + 2 * i), get_column_letter(5 + 2 * i)
        cat.add(f"{cat_col}2:{cat_col}{last}")
        score.add(f"{score_col}2:{score_col}{last}")

    info = wb.create_sheet("Instructions")
    for row in INSTRUCTIONS:
        info.append(row)
    info.column_dimensions["A"].width = 22
    info.column_dimensions["B"].width = 100
    for row in info.iter_rows():
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def add_system(system, path):
    key = pd.read_csv(OUT / "key.csv")
    if "repeat_of" not in key:
        key["repeat_of"] = pd.NA
    wb = load_workbook(path)
    raters = [ws.title for ws in wb if ws.title != "Instructions"]
    sheet_rows = {int(r[0]): (r[1], r[2]) for r in wb[raters[0]].iter_rows(min_row=2, values_only=True) if r[0]}
    existing = {(k.set, k.id, str(sheet_rows[k.item][1]).strip()): k.item for k in key.itertuples()}

    rows, reused = [], []
    for name, inputs in pick_sentences():
        inputs = inputs.sort_index()
        out = inputs[["id", "casual_input"]].merge(load_outputs(system, name, inputs), on="id")
        for r in out.itertuples():
            output = str(r.output).strip()
            if (name, r.id, output) in existing:
                reused.append(existing[(name, r.id, output)])
            else:
                rows.append({"set": name, "id": r.id, "input": r.casual_input, "output": output,
                             "systems": system, "repeat_of": None})

    rng = random.Random(ADD_SEED)
    for item in rng.sample(sorted(sheet_rows), N_REPEATS):
        k = key[key["item"] == item].iloc[0]
        rows.append({"set": k["set"], "id": k["id"], "input": sheet_rows[item][0], "output": sheet_rows[item][1],
                     "systems": None, "repeat_of": item})
    rng.shuffle(rows)
    start = max(sheet_rows) + 1
    for i, row in enumerate(rows):
        row["item"] = start + i

    for rater in raters:
        ws = wb[rater]
        for row in rows:
            for col, value in enumerate([row["item"], row["input"], row["output"]], 1):
                c = ws.cell(row=row["item"] + 1, column=col, value=value)
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for dv in ws.data_validations.dataValidation:
            col = str(dv.sqref).split(":")[0].rstrip("0123456789")
            dv.sqref = f"{dv.sqref} {col}{start + 1}:{col}{start + len(rows)}"
    wb.save(path)

    key.loc[key["item"].isin(reused), "systems"] += " " + system
    added = pd.DataFrame(rows)[["item", "set", "id", "systems", "repeat_of"]]
    key = pd.concat([key, added]).sort_values("item")
    key["repeat_of"] = key["repeat_of"].astype("Int64")
    key.to_csv(OUT / "key.csv", index=False)

    print(f"Appended items {start}-{start + len(rows) - 1} for {', '.join(raters)}: "
          f"{len(rows) - N_REPEATS} new outputs, {N_REPEATS} repeats")
    print(f"{len(reused)} {system} outputs matched an item already rated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", nargs="+")
    ap.add_argument("--add", metavar="SYSTEM", help="append one more system to an existing sheet")
    args = ap.parse_args()

    if args.add:
        add_system(args.add, OUT / "ratings.xlsx")
        return
    if not args.raters:
        ap.error("--raters is required to build a new sheet")

    items = build_items()
    OUT.mkdir(parents=True, exist_ok=True)
    raters = [r.capitalize() for r in args.raters]
    write_sheet(OUT / "ratings.xlsx", items, raters)
    pd.DataFrame([{"item": it["item"], "set": it["set"], "id": it["id"], "systems": " ".join(it["systems"])}
                  for it in items]).to_csv(OUT / "key.csv", index=False)

    n_pairs = sum(len(it["systems"]) for it in items)
    print(f"{len(items)} items to rate ({n_pairs} system outputs; identical outputs shown once)")
    print(f"Wrote ratings.xlsx (columns for {', '.join(raters)}) and key.csv to {OUT}")


if __name__ == "__main__":
    main()