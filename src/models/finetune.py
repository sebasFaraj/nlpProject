"""
Fine-tune mT5-base (full fine-tuning) or Qwen3-1.7B (LoRA) with the Hugging Face Trainer, as in
W9D2 and HW4. After every epoch the model rewrites the validation set, and the epoch with the best
validation BLEU is saved. Run once per learning rate.

Usage:
    python -m src.models.finetune --model mt5 --lr 3e-4 --smoke
    python -m src.models.finetune --model mt5 --lr 3e-4 --ckpt-root /content/drive/MyDrive/nlp_ckpt
    python -m src.models.finetune --model qwen --lr 5e-4 --ckpt-root /content/drive/MyDrive/nlp_ckpt
    python -m src.models.finetune --model qwen --lr 5e-4 --train-file data/splits/train_abbrev.csv --tag abbr

Writes: <ckpt-root>/<model>_lr<lr>/ (best epoch) and results/finetune/finetune_log.csv
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on a T4

import pandas as pd
import sacrebleu
import torch
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed

from src.evaluation.evaluate import rouge_l
from src.models.ft_common import (MAX_SOURCE_TOKENS, MODELS, MT5_PREFIX, QWEN_END, generate, load_base_model,
                                  load_tokenizer, qwen_prompt)

VAL = Path("data/splits/val.csv")
LOG = Path("results/finetune/finetune_log.csv")
EPOCHS = {"mt5": 8, "qwen": 3}
BATCH = {"mt5": 4, "qwen": 4}
ACCUM = {"mt5": 4, "qwen": 2}  # effective batch: mt5 4 x 4 = 16, qwen 4 x 2 = 8
# LoRA settings from the W10D3 instructor notebook
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])


def tokenize_fn(kind, tok):
    def fn(ex):
        if kind == "mt5":
            enc = tok(MT5_PREFIX + ex["casual_input"], truncation=True, max_length=MAX_SOURCE_TOKENS)
            labels = tok(text_target=ex["literary"], truncation=True, max_length=MAX_SOURCE_TOKENS)["input_ids"]
            return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
        # prompt and response form one sequence; loss only on the response (W10D1, HW4)
        prompt = tok(qwen_prompt(tok, ex["casual_input"]), add_special_tokens=False)["input_ids"]
        answer = tok(ex["literary"] + QWEN_END, add_special_tokens=False)["input_ids"][:MAX_SOURCE_TOKENS]
        return {"input_ids": prompt + answer, "attention_mask": [1] * (len(prompt) + len(answer)),
                "labels": [-100] * len(prompt) + answer}
    return fn


class ValBleu(TrainerCallback):
    """After each evaluation (every epoch): rewrite the validation set, log BLEU, save the best epoch."""

    def __init__(self, kind, tok, val, out_dir, info, smoke):
        self.kind, self.tok, self.val, self.out_dir, self.info, self.smoke = kind, tok, val, out_dir, info, smoke
        self.refs = val["literary"].astype(str).tolist()
        self.best = -1.0

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        device = next(model.parameters()).device
        preds = generate(model, self.tok, self.kind, self.val["casual_input"].tolist(), device,
                         batch_size=64 if self.kind == "mt5" else 32)
        bleu = sacrebleu.corpus_bleu(preds, [self.refs]).score
        rl = sum(map(rouge_l, preds, self.refs)) / len(self.refs)
        epoch = round(state.epoch)
        losses = [h["loss"] for h in state.log_history if "loss" in h]
        val_loss = metrics.get("eval_loss")
        print(f"epoch {epoch}: val loss {val_loss:.4f}, val BLEU {bleu:.2f}, val ROUGE-L {rl:.4f}")
        for x, p in list(zip(self.val["casual_input"], preds))[:2]:
            print(f"  IN : {x}\n  OUT: {p}")
        model.train()
        if self.smoke:
            return

        is_best = bleu > self.best
        LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {"time": datetime.now().isoformat(timespec="minutes"), **self.info, "epoch": epoch,
               "train_loss": round(losses[-1], 4) if losses else None, "val_loss": round(val_loss, 4),
               "val_bleu": round(bleu, 2), "val_rougeL": round(rl, 4), "best_so_far": is_best,
               "ckpt": str(self.out_dir)}
        pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
        if is_best:
            self.best = bleu
            self.out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(self.out_dir)
            self.tok.save_pretrained(self.out_dir)
            pd.DataFrame({"id": self.val["id"], "casual_input": self.val["casual_input"],
                          "literary_reference": self.refs, "output": preds}
                         ).to_csv(self.out_dir / "val_predictions.csv", index=False)
            (self.out_dir / "best.json").write_text(json.dumps(
                {**self.info, "best_epoch": epoch, "val_loss": round(val_loss, 4), "val_bleu": round(bleu, 2),
                 "val_rougeL": round(rl, 4)}, indent=2))
            print(f"  saved -> {self.out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mt5", "qwen"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--ckpt-root", default="checkpoints")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-file", default="data/splits/train.csv")
    ap.add_argument("--tag", help="added to the run name, e.g. abbr")
    ap.add_argument("--smoke", action="store_true", help="64 train / 16 val pairs, 1 epoch, saves nothing")
    args = ap.parse_args()

    kind = args.model
    epochs = 1 if args.smoke else (args.epochs or EPOCHS[kind])
    bs = args.batch_size or BATCH[kind]
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val = pd.read_csv(args.train_file), pd.read_csv(VAL)
    if args.smoke:
        train, val = train.head(64), val.head(16)
    run = f"{kind}_lr{args.lr:g}" + (f"_{args.tag}" if args.tag else "")
    out_dir = Path(args.ckpt_root) / run
    print(f"{run}: {len(train)} train, {len(val)} val, batch {bs}, {epochs} epochs, {device}")

    tok = load_tokenizer(kind)
    tok.padding_side = "right"
    model = load_base_model(kind, device)
    if kind == "qwen":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
        model.print_trainable_parameters()

    cols = ["casual_input", "literary"]
    train_tok = Dataset.from_pandas(train[cols], preserve_index=False).map(tokenize_fn(kind, tok), remove_columns=cols)
    val_tok = Dataset.from_pandas(val[cols], preserve_index=False).map(tokenize_fn(kind, tok), remove_columns=cols)

    targs = TrainingArguments(
        output_dir=str(Path("/tmp") / "trainer" / run), num_train_epochs=epochs, learning_rate=args.lr,
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs, gradient_accumulation_steps=ACCUM[kind],
        fp16=(kind == "qwen" and device.type == "cuda"),  # mT5 overflows in fp16, so it trains in fp32
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="no", logging_steps=50, report_to="none", seed=args.seed)
    info = {"run": run, "model": MODELS[kind], "train_file": args.train_file, "lr": args.lr, "batch_size": bs * ACCUM[kind],
            "max_epochs": epochs, "seed": args.seed, "lora": LORA if kind == "qwen" else None}
    trainer = Trainer(model=model, args=targs, train_dataset=train_tok, eval_dataset=val_tok,
                      data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                      callbacks=[ValBleu(kind, tok, val, out_dir, info, args.smoke)])
    trainer.train()


if __name__ == "__main__":
    main()