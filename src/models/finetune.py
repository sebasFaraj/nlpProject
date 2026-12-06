"""
Fine-tune mT5-base or Qwen3-1.7B (LoRA) on the train split. Keeps the epoch with the best
validation BLEU. Run once per learning rate.

Usage:
    python -m src.models.finetune --model mt5 --lr 3e-4 --smoke
    python -m src.models.finetune --model mt5 --lr 3e-4 --epochs 8
    python -m src.models.finetune --model qwen --lr 2e-4 --epochs 3 --ckpt-root /content/drive/MyDrive/nlp_ckpt

Writes: <ckpt-root>/<model>_lr<lr>/ and results/finetune/finetune_log.csv
"""

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from torch.utils.data import DataLoader

from src.evaluation.evaluate import rouge_l
from src.models.ft_common import (MAX_SOURCE_TOKENS, MODELS, MT5_PREFIX, QWEN_END, autocast_for, generate,
                                  load_base_model, load_tokenizer, qwen_prompt)

TRAIN = Path("data/splits/train.csv")
VAL = Path("data/splits/val.csv")
LOG = Path("results/finetune/finetune_log.csv")
DEFAULT_BATCH = {"mt5": 16, "qwen": 8}
DEFAULT_EPOCHS = {"mt5": 8, "qwen": 3}
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def build_examples(kind, tok, df):
    examples = []
    for x, y in zip(df["casual_input"].astype(str), df["literary"].astype(str)):
        if kind == "mt5":
            ids = tok(MT5_PREFIX + x, truncation=True, max_length=MAX_SOURCE_TOKENS)["input_ids"]
            labels = tok(text_target=y, truncation=True, max_length=MAX_SOURCE_TOKENS)["input_ids"]
        else:
            # loss only on the answer
            prompt = tok(qwen_prompt(tok, x), add_special_tokens=False)["input_ids"]
            answer = tok(y + QWEN_END, add_special_tokens=False)["input_ids"][:MAX_SOURCE_TOKENS]
            ids, labels = prompt + answer, [-100] * len(prompt) + answer
        examples.append((ids, labels))
    return examples


def collate(pad_id):
    def fn(batch):
        n_in = max(len(b[0]) for b in batch)
        n_lab = max(len(b[1]) for b in batch)
        return {
            "input_ids": torch.tensor([b[0] + [pad_id] * (n_in - len(b[0])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b[0]) + [0] * (n_in - len(b[0])) for b in batch]),
            "labels": torch.tensor([b[1] + [-100] * (n_lab - len(b[1])) for b in batch]),
        }
    return fn


def make_model(kind, device):
    model = load_base_model(kind, device)
    if kind == "qwen":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mt5", "qwen"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--ckpt-root", default="checkpoints")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="quick crash test, saves nothing")
    args = ap.parse_args()

    kind = args.model
    epochs = 1 if args.smoke else (args.epochs or DEFAULT_EPOCHS[kind])
    bs = args.batch_size or DEFAULT_BATCH[kind]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val = pd.read_csv(TRAIN), pd.read_csv(VAL)
    if args.smoke:
        train, val = train.head(64), val.head(16)
    run_name = f"{kind}_lr{args.lr:g}"
    out_dir = Path(args.ckpt_root) / run_name
    print(f"{run_name}: {len(train)} train, {len(val)} val, batch {bs}, {epochs} epochs, {device}")

    tok = load_tokenizer(kind)
    model = make_model(kind, device)
    loader = DataLoader(build_examples(kind, tok, train), batch_size=bs, shuffle=True,
                        collate_fn=collate(tok.pad_token_id),
                        generator=torch.Generator().manual_seed(args.seed))

    from transformers import get_linear_schedule_with_warmup
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(kind == "qwen" and device.type == "cuda"))

    refs = val["literary"].astype(str).tolist()
    best_bleu = -1.0
    for epoch in range(1, epochs + 1):
        t0, losses = time.time(), []
        model.train()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast_for(kind, device):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(loader)} loss {sum(losses[-50:]) / 50:.4f}")

        preds = generate(model, tok, kind, val["casual_input"].tolist(), device,
                         batch_size=64 if kind == "mt5" else 32)
        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        rl = sum(map(rouge_l, preds, refs)) / len(refs)
        minutes = (time.time() - t0) / 60
        train_loss = sum(losses) / len(losses)
        print(f"epoch {epoch}: loss {train_loss:.4f}, val BLEU {bleu:.2f}, val ROUGE-L {rl:.4f}, {minutes:.1f} min")
        for x, p in list(zip(val["casual_input"], preds))[:2]:
            print(f"  IN : {x}\n  OUT: {p}")

        if args.smoke:
            continue
        is_best = bleu > best_bleu
        LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {"time": datetime.now().isoformat(timespec="minutes"), "run": run_name, "model": MODELS[kind],
               "lr": args.lr, "batch_size": bs, "epoch": epoch, "max_epochs": epochs,
               "train_loss": round(train_loss, 4), "val_bleu": round(bleu, 2), "val_rougeL": round(rl, 4),
               "best_so_far": is_best, "minutes": round(minutes, 1), "ckpt": str(out_dir)}
        pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)

        if is_best:
            best_bleu = bleu
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            pd.DataFrame({"id": val["id"], "casual_input": val["casual_input"], "literary_reference": refs,
                          "output": preds}).to_csv(out_dir / "val_predictions.csv", index=False)
            (out_dir / "best.json").write_text(json.dumps({
                "run": run_name, "kind": kind, "base_model": MODELS[kind], "lr": args.lr, "batch_size": bs,
                "best_epoch": epoch, "max_epochs": epochs, "val_bleu": round(bleu, 2),
                "val_rougeL": round(rl, 4), "seed": args.seed,
                "optimizer": "AdamW, weight decay 0.01, linear schedule, 6% warmup, grad clip 1.0",
                "lora": LORA if kind == "qwen" else None, "decoding": "greedy, max 128 new tokens",
            }, indent=2))
            print(f"  saved -> {out_dir}")

    print(f"\nBest val BLEU for {run_name}: {best_bleu:.2f}")


if __name__ == "__main__":
    main()
