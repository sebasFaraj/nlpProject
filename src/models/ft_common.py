"""Model loading, prompts and generation shared by finetune.py and predict.py."""

import re

import torch

MODELS = {"mt5": "google/mt5-base", "qwen": "Qwen/Qwen3-1.7B"}
MT5_PREFIX = "literario: "
MAX_SOURCE_TOKENS = 128
MAX_NEW_TOKENS = 128
QWEN_END = "<|im_end|>"

# same prompt as the Gemini zero-shot baseline
INSTRUCTIONS = ("Rewrite the following casual Spanish text as polished literary Spanish, in the style of "
                "South American literary prose. Correct any spelling, accent, or grammar errors. "
                "Keep exactly the same meaning. Return only the rewritten text.")


def qwen_prompt(tok, casual):
    msgs = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": str(casual)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_tokenizer(kind, path=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path or MODELS[kind])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(kind, device):
    # mT5 in fp32 (it overflows in fp16). Qwen's frozen weights in fp16 so it fits on a T4;
    # the LoRA adapters peft adds on top stay in fp32.
    if kind == "mt5":
        from transformers import AutoModelForSeq2SeqLM
        return AutoModelForSeq2SeqLM.from_pretrained(MODELS["mt5"], dtype=torch.float32).to(device)
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODELS["qwen"], dtype=torch.float16).to(device)


def load_finetuned(kind, ckpt, device):
    if kind == "mt5":
        from transformers import AutoModelForSeq2SeqLM
        model = AutoModelForSeq2SeqLM.from_pretrained(ckpt, dtype=torch.float32).to(device)
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(load_base_model("qwen", device), ckpt).to(device)
    model.eval()
    return model


THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
QUOTES = "\"'«»“”"


def clean_output(s):
    s = THINK.sub("", str(s)).replace(QWEN_END, "")
    s = " ".join(s.split())
    if len(s) > 1 and s[0] in QUOTES and s[-1] in QUOTES:
        s = s[1:-1].strip()
    return s


@torch.no_grad()
def generate(model, tok, kind, texts, device, batch_size=32):
    """Greedy decoding."""
    model.eval()
    side = tok.padding_side
    tok.padding_side = "right" if kind == "mt5" else "left"  # decoder-only models need left padding to generate
    outs = []
    try:
        for i in range(0, len(texts), batch_size):
            chunk = [str(t) for t in texts[i:i + batch_size]]
            if kind == "mt5":
                enc = tok([MT5_PREFIX + t for t in chunk], return_tensors="pt", padding=True,
                          truncation=True, max_length=MAX_SOURCE_TOKENS).to(device)
                ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False)
                dec = tok.batch_decode(ids, skip_special_tokens=True)
            else:
                enc = tok([qwen_prompt(tok, t) for t in chunk], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(device)
                ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
                dec = tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs += [clean_output(d) for d in dec]
    finally:
        tok.padding_side = side
    return outs