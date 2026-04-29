"""
Qwen2.5-7B-Instruct GEMBA only — re-adds GEMBA columns that were overwritten.
"""
import os, re, random
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

GEMBA_PROMPT = """Score the following translation from English to Marathi on a continuous scale from 0 to 100, where a score of zero means "no meaning preserved" and a score of one hundred means "perfect meaning and grammar".

English source: {src}
Marathi translation: {mt}

Respond with a single integer score between 0 and 100 and nothing else."""

def generate(tokenizer, model, user_text, max_new=16):
    msgs = [
        {"role": "system", "content": "You are a careful translation quality annotator."},
        {"role": "user", "content": user_text},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

def parse_score(text):
    if not text: return None
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m: return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None

def score_all(tokenizer, model, pairs, label):
    scores, raws = [], []
    print(f"\n[GEMBA] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        raw = generate(tokenizer, model, GEMBA_PROMPT.format(src=s if s else "(empty)", mt=m))
        scores.append(parse_score(raw))
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            print(f"  {i+1}/{len(pairs)}")
    return scores, raws

def main():
    print("Loading Qwen2.5-7B-Instruct...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    df = pd.read_csv("scores/qwen_llm_judge.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    rand_src = df["sent_written"].tolist()
    random.shuffle(rand_src)
    for i in range(len(rand_src)):
        if rand_src[i] == df["sent_written"].iloc[i]:
            j = (i + 1) % len(rand_src)
            rand_src[i], rand_src[j] = rand_src[j], rand_src[i]

    pairs = {
        "A": list(zip(df["sent_written"], df["mt_broken"])),
        "B": list(zip(df["sent_written"], df["gt"])),
        "C": list(zip(df["sent_meant"],   df["mt_broken"])),
        "D": list(zip(df["sent_meant"],   df["gt"])),
        "random": list(zip(rand_src,      df["mt_broken"])),
        "empty":  list(zip([""]*len(df),  df["mt_broken"])),
    }

    for label, p in pairs.items():
        s, r = score_all(tokenizer, model, p, label)
        df[f"gemba_{label}"] = s
        if label in ("A", "B"):
            df[f"gemba_{label}_raw"] = r
        df.to_csv("scores/qwen_llm_judge.csv", index=False)

    # Quick summary
    print(f"\n{'='*60}")
    print("GEMBA (Qwen-7B) means:")
    for label in ["A", "B", "C", "D", "random", "empty"]:
        vals = [v for v in df[f"gemba_{label}"] if v is not None and not pd.isna(v)]
        print(f"  QE_{label}: {np.mean(vals):.2f}  (valid={len(vals)}/{len(df)})")

if __name__ == "__main__":
    main()
