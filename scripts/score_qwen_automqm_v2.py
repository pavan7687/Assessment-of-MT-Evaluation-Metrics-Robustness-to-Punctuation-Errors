"""
AutoMQM v2 with stricter prompt + few-shot JSON example + lenient parser.
Only re-runs AutoMQM (GEMBA results from previous run are preserved).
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

SEV_WEIGHT = {"minor": 1, "major": 5, "critical": 10}

AUTOMQM_SYSTEM = "You are a strict MQM (Multidimensional Quality Metrics) translation error annotator. You ALWAYS respond with only a JSON array and nothing else."

AUTOMQM_USER = """Annotate translation errors in the Marathi translation of the English source.

Return ONLY a JSON array. Each error object must have exactly these keys:
  "text" (string, the problematic span in the Marathi translation)
  "severity" ("minor", "major", or "critical")
  "category" ("accuracy", "fluency", "style", or "terminology")

If there are no errors, return an empty array: []

Example 1:
English source: "The cat sat on the mat."
Marathi translation: "मांजर चटईवर बसले."
Output: []

Example 2:
English source: "Please call me tomorrow."
Marathi translation: "कृपया आज मला फोन करा."
Output: [{{"text": "आज", "severity": "major", "category": "accuracy"}}]

Now annotate this pair:
English source: {src}
Marathi translation: {mt}
Output:"""

def build_prompt(src, mt):
    return AUTOMQM_USER.format(src=src if src else "(empty)", mt=mt)

def generate(tokenizer, model, user_text, max_new=400):
    msgs = [
        {"role": "system", "content": AUTOMQM_SYSTEM},
        {"role": "user",   "content": user_text},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

def parse_automqm_lenient(text):
    """Try multiple strategies to extract error list."""
    if not text:
        return 100, []  # empty reply -> assume no errors, perfect score

    # strip code fences
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)

    # strategy 1: full text is valid JSON
    try:
        errs = json.loads(text.strip())
        if isinstance(errs, list):
            return compute_score(errs), errs
    except Exception:
        pass

    # strategy 2: find first [...] block (non-greedy)
    matches = re.findall(r"\[[^\[\]]*\]", text, flags=re.DOTALL)
    for m in matches:
        try:
            errs = json.loads(m)
            if isinstance(errs, list):
                return compute_score(errs), errs
        except Exception:
            continue

    # strategy 3: find a nested [...] (greedy, for arrays of objects)
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if m:
        try:
            errs = json.loads(m.group(0))
            if isinstance(errs, list):
                return compute_score(errs), errs
        except Exception:
            pass

    # strategy 4: if the reply mentions "no errors" or is empty-ish
    low = text.lower()
    if any(p in low for p in ["no errors", "no error", "[]", "empty"]):
        return 100, []

    # fallback: unparseable but also no detected errors -> treat as score unknown
    return None, []

def compute_score(errors):
    penalty = 0
    for e in errors:
        if not isinstance(e, dict):
            continue
        sev = str(e.get("severity", "minor")).lower()
        penalty += SEV_WEIGHT.get(sev, 1)
    penalty = min(penalty, 100)
    return max(0, 100 - penalty)

def score_automqm(tokenizer, model, pairs, label):
    scores, errs_list, raws = [], [], []
    print(f"\n[AutoMQM v2] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        raw = generate(tokenizer, model, build_prompt(s, m))
        score, errs = parse_automqm_lenient(raw)
        scores.append(score)
        errs_list.append(json.dumps(errs, ensure_ascii=False))
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            parsed = sum(1 for v in scores if v is not None)
            print(f"  {i+1}/{len(pairs)}  parsed={parsed}")
    return scores, errs_list, raws

def safe_mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float("nan")

def safe_r(x, y):
    p = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(p) < 3: return float("nan")
    xs = np.array([q[0] for q in p]); ys = np.array([q[1] for q in p])
    if np.std(xs) == 0 or np.std(ys) == 0: return float("nan")
    return pearsonr(xs, ys)[0]

def main():
    print("Loading Qwen2.5-7B-Instruct...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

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

    # keep existing GEMBA in the csv; add new automqm_v2 cols
    out_csv = "scores/qwen_llm_judge.csv"

    aA, aA_err, aA_raw = score_automqm(tokenizer, model, pairs_A, "QE_A")
    df["automqm_v2_A"] = aA; df["automqm_v2_A_errors"] = aA_err; df["automqm_v2_A_raw"] = aA_raw
    df.to_csv(out_csv, index=False)

    aB, aB_err, aB_raw = score_automqm(tokenizer, model, pairs_B, "QE_B")
    df["automqm_v2_B"] = aB; df["automqm_v2_B_errors"] = aB_err; df["automqm_v2_B_raw"] = aB_raw
    df.to_csv(out_csv, index=False)

    aC, _, _ = score_automqm(tokenizer, model, pairs_C, "QE_C")
    df["automqm_v2_C"] = aC; df.to_csv(out_csv, index=False)

    aD, _, _ = score_automqm(tokenizer, model, pairs_D, "QE_D")
    df["automqm_v2_D"] = aD; df.to_csv(out_csv, index=False)

    aR, _, _ = score_automqm(tokenizer, model, pairs_R, "QE_random")
    df["automqm_v2_random"] = aR; df.to_csv(out_csv, index=False)

    aE, _, _ = score_automqm(tokenizer, model, pairs_E, "QE_empty")
    df["automqm_v2_empty"] = aE; df.to_csv(out_csv, index=False)

    # report
    print(f"\n{'='*70}")
    print("AutoMQM v2 SMART vs DUMB TEST  (Qwen2.5-7B-Instruct)")
    print(f"{'='*70}")
    valid = lambda x: sum(1 for v in x if v is not None)
    print(f"\nValid scores: A={valid(aA)}, B={valid(aB)}, C={valid(aC)}, "
          f"D={valid(aD)}, rand={valid(aR)}, empty={valid(aE)}")

    print("\n--- Mean Scores (0-100) ---")
    print(f"QE_A (broken_src + mt_broken):   {safe_mean(aA):.2f}")
    print(f"QE_B (broken_src + gt):          {safe_mean(aB):.2f}")
    print(f"QE_C (clean_src + mt_broken):    {safe_mean(aC):.2f}")
    print(f"QE_D (clean_src + gt):           {safe_mean(aD):.2f}")
    print(f"QE_random (random_src + mt):     {safe_mean(aR):.2f}")
    print(f"QE_empty (empty_src + mt):       {safe_mean(aE):.2f}")

    print("\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {safe_r(aA, aC):.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {safe_r(aA, aB):.4f}")
    print(f"QE_A vs QE_random (vs random src):     {safe_r(aA, aR):.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {safe_r(aA, aE):.4f}")

    drop_rnd = safe_mean(aA) - safe_mean(aR)
    drop_emp = safe_mean(aA) - safe_mean(aE)
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_rnd:.2f}")
    print(f"Score drop with empty source:  {drop_emp:.2f}")
    if abs(drop_rnd) < 2 and abs(drop_emp) < 2:
        print(">> Model likely IGNORES source")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B mean: {safe_mean(aB):.2f}   QE_A mean: {safe_mean(aA):.2f}")
    if safe_mean(aB) >= safe_mean(aA) - 2:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    gt_higher = sum(1 for a, b in zip(aA, aB) if a is not None and b is not None and b >= a)
    valid_AB = sum(1 for a, b in zip(aA, aB) if a is not None and b is not None)
    print(f"Sentences where gt >= mt_broken: {gt_higher}/{valid_AB}")

    print(f"\nSaved to {out_csv}")

if __name__ == "__main__":
    main()
