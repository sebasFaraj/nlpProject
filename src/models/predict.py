"""
Rewrite input sets with a fine-tuned model (best run by val BLEU) or with untuned Qwen3.

Usage:
    python -m src.models.predict --system mt5_ft --ckpt-root /content/drive/MyDrive/nlp_ckpt
    python -m src.models.predict --system qwen_ft --sets test test_abbrev --ckpt-root /content/drive/MyDrive/nlp_ckpt
    python -m src.models.predict --system qwen_zeroshot
    python -m src.models.predict --system qwen_ft_abbr --ckpt-root /content/drive/MyDrive/nlp_ckpt

Systems: mt5_ft, qwen_ft, qwen_zeroshot, and mt5_ft_abbr / qwen_ft_abbr (trained with abbreviations)
Sets:    test, test_abbrev, own (default: all that exist)

Writes: results/outputs/<system>__<set>.csv and a line per run in results/finetune/predict_log.csv
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from src.models.ft_common import MODELS, generate, load_base_model, load_finetuned, load_tokenizer

SETS = {
    "test": Path("data/splits/test.csv"),
    "test_abbrev": Path("data/splits/test_abbrev.csv"),
    "own": Path("data/own/own_sentences.csv"),
}
SYSTEMS = {"mt5_ft": "mt5", "qwen_ft": "qwen", "qwen_zeroshot": "qwen", "mt5_ft_abbr": "mt5", "qwen_ft_abbr": "qwen"}
FT_LOG = Path("results/finetune/finetune_log.csv")
OUT = Path("results/outputs")
LOG = Path("results/finetune/predict_log.csv")


def best_checkpoint(kind, ckpt_root, abbr):
    log = pd.read_csv(FT_LOG)
    log = log[(log["model"] == MODELS[kind]) & (log["run"].str.endswith("_abbr") == abbr)]
    if log.empty:
        raise SystemExit(f"No {kind} runs in {FT_LOG}. Run finetune.py first.")
    best = log.loc[log["val_bleu"].idxmax()]
    ckpt = Path(ckpt_root) / best["run"] if ckpt_root else Path(best["ckpt"])
    print(f"best {kind} run: {best['run']} (epoch {best['epoch']}, val BLEU {best['val_bleu']}) -> {ckpt}")
    return ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--sets", nargs="+", choices=SETS)
    ap.add_argument("--ckpt-root", help="where finetune.py saved checkpoints (default: path in the log)")
    ap.add_argument("--batch-size", type=int)
    args = ap.parse_args()

    kind = SYSTEMS[args.system]
    sets = args.sets or [s for s, p in SETS.items() if p.exists()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.system == "qwen_zeroshot":
        ckpt = MODELS["qwen"]
        tok, model = load_tokenizer("qwen"), load_base_model("qwen", device)
    else:
        ckpt = best_checkpoint(kind, args.ckpt_root, args.system.endswith("_abbr"))
        tok, model = load_tokenizer(kind, ckpt), load_finetuned(kind, ckpt, device)
    bs = args.batch_size or (64 if kind == "mt5" else 32)

    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for name in sets:
        df = pd.read_csv(SETS[name])
        preds = generate(model, tok, kind, df["casual_input"].tolist(), device, batch_size=bs)
        out = pd.DataFrame({
            "id": df["id"],
            "casual_input": df["casual_input"],
            "literary_reference": df["literary"] if "literary" in df else "",
            "output": preds,
        })
        path = OUT / f"{args.system}__{name}.csv"
        out.to_csv(path, index=False)
        print(f"{name}: {len(out)} rows -> {path}")
        for r in out.head(2).itertuples():
            print(f"  IN : {r.casual_input}\n  OUT: {r.output}")
        pd.DataFrame([{"time": datetime.now().isoformat(timespec="minutes"), "system": args.system,
                       "set": name, "n": len(out), "checkpoint": str(ckpt)}]
                     ).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


if __name__ == "__main__":
    main()
