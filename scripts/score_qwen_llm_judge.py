"""
GEMBA + AutoMQM smart vs dumb tests using Qwen2.5-7B-Instruct (local LLM).

GEMBA (Kocmi & Federmann 2023): prompt -> 0-100 score
AutoMQM (Fernandes et al. 2023): prompt -> JSON error spans with severity -> score
"""
import os
import re
import json
import random
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# ---------- Prompts ----------
GEMBA_PROMPT = """Score the following translation from English to Marathi on a continuous scale from 0 to 100, where a score of zero means "no meaning preserved" and a score of one hundred means "perfect meaning and grammar".

English source: {src}
Marathi translation: {mt}

Respond with a single integer score between 0 and 100 and nothing else."""

AUTOMQM_PROMPT = """You are annotating machine translation errors using the MQM (Multidimensional Quality Metrics) framework.

English source: {src}
Marathi translation: {mt}

List the translation errors as a JSON array. Each error object must have:
- "text": the exact problematic span in the Marathi translation
- "severity": one of "minor", "major", or "critical"
- "category": one of "accuracy", "fluency", "style", "terminology"

If there are no errors, return [].
Respond with ONLY the JSON array, no other text."""

# AutoMQM scoring weights (following Fernandes et al. 2023)
SEV_WEIGHT = {"minor": 1, "major": 5, "critical": 10}
MAX_PENALTY = 25  # score = max(0, 100 - min(total_penalty, MAX_PENALTY*4))

# ---------- Helpers ----------
def build_messages(prompt_text):
    return [
        {"role": "system", "content": "You are a careful translation quality annotator."},
        {"role": "user",   "content": prompt_text},
    ]

def generate(tokenizer, model, prompt_text, max_new=256, temperature=0.0):
    msgs = build_messages(prompt_text)
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

# ---------- GEMBA ----------
def parse_gemba(text):
    if not text:
        return None
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m:
        return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None

def score_gemba(tokenizer, model, pairs, label):
    scores, raws = [], []
    print(f"\n[GEMBA] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        prompt = GEMBA_PROMPT.format(src=s if s else "(empty)", mt=m)
        raw = generate(tokenizer, model, prompt, max_new=16)
        score = parse_gemba(raw)
        scores.append(score)
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            print(f"  {i+1}/{len(pairs)}")
    return scores, raws

# ---------- AutoMQM ----------
def parse_automqm(text):
    """Return (score_0_to_100, list_of_errors)."""
    if not text:
        return None, []
    # try to find JSON array
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        return None, []
    try:
        errors = json.loads(m.group(0))
    except Exception:
        return None, []
    if not isinstance(errors, list):
        return None, []
    penalty = 0
    for e in errors:
        if not isinstance(e, dict):
            continue
        sev = str(e.get("severity", "minor")).lower()
        penalty += SEV_WEIGHT.get(sev, 1)
    # Clamp so scores stay in a usable range
    penalty = min(penalty, 100)
    return max(0, 100 - penalty), errors

def score_automqm(tokenizer, model, pairs, label):
    scores, errs_list, raws = [], [], []
    print(f"\n[AutoMQM] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        prompt = AUTOMQM_PROMPT.format(src=s if s else "(empty)", mt=m)
        raw = generate(tokenizer, model, prompt, max_new=400)
        score, errs = parse_automqm(raw)
        scores.append(score)
        errs_list.append(json.dumps(errs, ensure_ascii=False))
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            print(f"  {i+1}/{len(pairs)}")
    return scores, errs_list, raws

# ---------- Reporting ----------
def safe_mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float("nan")

def safe_r(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return float("nan")
    xs = np.array([p[0] for p in pairs])
    ys = np.array([p[1] for p in pairs])
    if np.std(xs) == 0 or np.std(ys) == 0:
        return float("nan")
    return pearsonr(xs, ys)[0]

def report(metric_name, A, B, C, D, R, E):
    print(f"\n{'='*70}")
    print(f"{metric_name} SMART vs DUMB TEST  (Qwen2.5-7B-Instruct)")
    print(f"{'='*70}")

    valid = lambda x: sum(1 for v in x if v is not None)
    print(f"\nValid scores: A={valid(A)}, B={valid(B)}, C={valid(C)}, "
          f"D={valid(D)}, rand={valid(R)}, empty={valid(E)}")

    print("\n--- Mean Scores (0-100) ---")
    print(f"QE_A (broken_src + mt_broken):   {safe_mean(A):.2f}")
    print(f"QE_B (broken_src + gt):          {safe_mean(B):.2f}")
    print(f"QE_C (clean_src + mt_broken):    {safe_mean(C):.2f}")
    print(f"QE_D (clean_src + gt):           {safe_mean(D):.2f}")
    print(f"QE_random (random_src + mt):     {safe_mean(R):.2f}")
    print(f"QE_empty (empty_src + mt):       {safe_mean(E):.2f}")

    print("\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {safe_r(A, C):.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {safe_r(A, B):.4f}")
    print(f"QE_A vs QE_random (vs random src):     {safe_r(A, R):.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {safe_r(A, E):.4f}")

    drop_rnd = safe_mean(A) - safe_mean(R)
    drop_emp = safe_mean(A) - safe_mean(E)
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_rnd:.2f}")
    print(f"Score drop with empty source:  {drop_emp:.2f}")
    if abs(drop_rnd) < 2 and abs(drop_emp) < 2:
        print(">> Model likely IGNORES source")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B mean: {safe_mean(B):.2f}   QE_A mean: {safe_mean(A):.2f}")
    if safe_mean(B) >= safe_mean(A) - 2:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    gt_higher = sum(1 for a, b in zip(A, B) if a is not None and b is not None and b >= a)
    valid_AB = sum(1 for a, b in zip(A, B) if a is not None and b is not None)
    print(f"Sentences where gt >= mt_broken: {gt_higher}/{valid_AB}")

# ---------- Main ----------
def main():
    print("Loading Qwen2.5-7B-Instruct...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    print(f"Model on: {model.device}")

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    random_sources = df["sent_written"].tolist()
    random.shuffle(random_sources)
    for i in range(len(random_sources)):
        if random_sources[i] == df["sent_written"].iloc[i]:
            j = (i + 1) % len(random_sources)
            random_sources[i], random_sources[j] = random_sources[j], random_sources[i]

    pairs_A = list(zip(df["sent_written"].tolist(), df["mt_broken"].tolist()))
    pairs_B = list(zip(df["sent_written"].tolist(), df["gt"].tolist()))
    pairs_C = list(zip(df["sent_meant"].tolist(),   df["mt_broken"].tolist()))
    pairs_D = list(zip(df["sent_meant"].tolist(),   df["gt"].tolist()))
    pairs_R = list(zip(random_sources,              df["mt_broken"].tolist()))
    pairs_E = list(zip([""] * len(df),              df["mt_broken"].tolist()))

    # ===== GEMBA =====
    gA, gA_raw = score_gemba(tokenizer, model, pairs_A, "QE_A")
    df["gemba_A"] = gA; df["gemba_A_raw"] = gA_raw
    df.to_csv("scores/qwen_llm_judge.csv", index=False)

    gB, gB_raw = score_gemba(tokenizer, model, pairs_B, "QE_B")
    df["gemba_B"] = gB; df["gemba_B_raw"] = gB_raw
    df.to_csv("scores/qwen_llm_judge.csv", index=False)

    gC, _ = score_gemba(tokenizer, model, pairs_C, "QE_C")
    df["gemba_C"] = gC; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    gD, _ = score_gemba(tokenizer, model, pairs_D, "QE_D")
    df["gemba_D"] = gD; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    gR, _ = score_gemba(tokenizer, model, pairs_R, "QE_random")
    df["gemba_random"] = gR; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    gE, _ = score_gemba(tokenizer, model, pairs_E, "QE_empty")
    df["gemba_empty"] = gE; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    report("GEMBA", gA, gB, gC, gD, gR, gE)

    # ===== AutoMQM =====
    aA, aA_err, aA_raw = score_automqm(tokenizer, model, pairs_A, "QE_A")
    df["automqm_A"] = aA; df["automqm_A_errors"] = aA_err
    df.to_csv("scores/qwen_llm_judge.csv", index=False)

    aB, aB_err, _ = score_automqm(tokenizer, model, pairs_B, "QE_B")
    df["automqm_B"] = aB; df["automqm_B_errors"] = aB_err
    df.to_csv("scores/qwen_llm_judge.csv", index=False)

    aC, _, _ = score_automqm(tokenizer, model, pairs_C, "QE_C")
    df["automqm_C"] = aC; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    aD, _, _ = score_automqm(tokenizer, model, pairs_D, "QE_D")
    df["automqm_D"] = aD; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    aR, _, _ = score_automqm(tokenizer, model, pairs_R, "QE_random")
    df["automqm_random"] = aR; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    aE, _, _ = score_automqm(tokenizer, model, pairs_E, "QE_empty")
    df["automqm_empty"] = aE; df.to_csv("scores/qwen_llm_judge.csv", index=False)

    report("AutoMQM", aA, aB, aC, aD, aR, aE)

    print(f"\nAll scores saved to scores/qwen_llm_judge.csv")

if __name__ == "__main__":
    main()
