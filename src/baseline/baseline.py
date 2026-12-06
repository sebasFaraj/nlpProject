"""
Gemini baseline (zero-shot and few-shot). On the test set it also writes the copy-input outputs.

Usage:
    python -m src.baseline.baseline --limit 10        # quick check on 10 sentences
    python -m src.baseline.baseline                   # test set (resumes if stopped)
    python -m src.baseline.baseline --set test_abbrev
    python -m src.baseline.baseline --set own

Writes: results/baseline/ for the test set, results/outputs/gemini_<prompt>__<set>.csv for the others
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.common import GEMINI_MODEL, call_gemini, run_parallel

TRAIN = Path("data/splits/train.csv")
SETS = {
    "test": Path("data/splits/test.csv"),
    "test_abbrev": Path("data/splits/test_abbrev.csv"),
    "own": Path("data/own/own_sentences.csv"),
}
RESULTS = Path("results/baseline")
OUTPUTS = Path("results/outputs")
TEMPERATURE = 0.0
N_SHOTS = 5

INSTRUCTIONS = ("Rewrite the following casual Spanish text as polished literary Spanish, in the style of "
                "South American literary prose. Correct any spelling, accent, or grammar errors. "
                "Keep exactly the same meaning. Return only the rewritten text.")


def few_shot_prompt():
    ex = pd.read_csv(TRAIN).sample(n=N_SHOTS, random_state=42)
    shots = "\n\n".join(f"Casual: {r.casual_input}\nLiterary: {r.literary}" for r in ex.itertuples())
    return f"{INSTRUCTIONS}\n\nExamples:\n\n{shots}", list(ex["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N test sentences (trial run)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", choices=SETS, default="test")
    args = ap.parse_args()

    test = pd.read_csv(SETS[args.set])
    suffix = ""
    if args.limit:
        test, suffix = test.head(args.limit), "_trial"
    if "literary" not in test:
        test["literary"] = ""
    rows = [dict(id=r.id, casual_input=r.casual_input, literary_reference=r.literary) for r in test.itertuples()]

    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if args.set == "test":
        # Copy-input: the "do nothing" reference point.
        cp = pd.DataFrame(rows)
        cp["output"] = cp["casual_input"]
        cp.to_csv(RESULTS / f"copy_input{suffix}.csv", index=False)

    fs_prompt, fs_ids = few_shot_prompt()
    systems = {"zeroshot": INSTRUCTIONS, "fewshot": fs_prompt}
    for name, system in systems.items():
        print(f"\n== {name} ==")
        path = (RESULTS / f"baseline_{name}{suffix}.csv" if args.set == "test"
                else OUTPUTS / f"gemini_{name}__{args.set}{suffix}.csv")
        out = run_parallel(rows, lambda r, s=system: {"output": call_gemini(s, r["casual_input"], TEMPERATURE)},
                           path, workers=args.workers)
        if args.limit:
            for r in out.head(3).itertuples():
                print(f"\n  IN : {r.casual_input}\n  OUT: {r.output}\n  REF: {r.literary_reference}")

    log_name = "baseline_log" if args.set == "test" else f"baseline_log_{args.set}"
    (RESULTS / f"{log_name}{suffix}.txt").write_text(
        f"model: {GEMINI_MODEL}\ndate: {datetime.now().isoformat(timespec='minutes')}\n"
        f"temperature: {TEMPERATURE}\ninput set: {args.set} ({len(rows)} sentences)\n"
        f"few-shot example ids (from train, seed 42): {fs_ids}\n\n"
        f"ZERO-SHOT PROMPT (system instruction; the casual sentence is the user message):\n{INSTRUCTIONS}\n\n"
        f"FEW-SHOT PROMPT:\n{fs_prompt}\n", encoding="utf-8")
    print("\nDone. Next: python -m src.evaluation.evaluate")


if __name__ == "__main__":
    main()