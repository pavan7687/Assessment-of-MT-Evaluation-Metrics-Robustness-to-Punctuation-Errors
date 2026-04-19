"""
AutoMQM v3 - Fix 2: force overall quality judgement BEFORE listing errors.
If Qwen judges quality low, mark the whole translation as one critical error.
Uses Qwen's proven GEMBA strength to guard against the empty-list failure mode.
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

AUTOMQM_SYSTEM = "You are a strict MQM (Multidimensional Quality Metrics) translation error annotator. You always respond with only a JSON object and nothing else."

AUTOMQM_USER = """You will evaluate the quality of a Marathi translation of an English source.

First, judge the OVERALL quality of the translation on a 0-100 scale:
  0   = translation has NOTHING to do with the source (wrong language, wrong topic, random text)
  50  = partial match, many severe problems
  100 = perfect meaning and grammar

Then list specific errors in the Marathi translation.

SPECIAL RULE: If overall_score < 40, the translation is fundamentally broken (wrong meaning entirely, or unrelated to source). In this case, you MUST mark the entire Marathi translation as ONE critical error with severity "critical". Do NOT return an empty errors list when overall_score < 40.

Return ONLY a JSON object with this exact structure:
{{
  "overall_score": <integer 0-100>,
  "errors": [
    {{"text": "<span from Marathi>", "severity": "minor"|"major"|"critical", "category": "accuracy"|"fluency"|"style"|"terminology"}}
  ]
}}

Example 1 (perfect translation):
English: "The cat sat on the mat."
Marathi: "मांजर चटईवर बसले."
Output: {{"overall_score": 100, "errors": []}}

Example 2 (minor word error):
English: "Please call me tomorrow."
Marathi: "कृपया आज मला फोन करा."
Output: {{"overall_score": 75, "errors": [{{"text": "आज", "severity": "major", "category": "accuracy"}}]}}

Example 3 (unrelated source and translation):
English: "The weather is nice today."
Marathi: "मुख्यमंत्र्यांनी नवीन योजना जाहीर केली."
Output: {{"overall_score": 5, "errors": [{{"text": "मुख्यमंत्र्यांनी नवीन योजना जाहीर केली", "severity": "critical", "category": "accuracy"}}]}}

Now evaluate this pair:
English source: {src}
Marathi translation: {mt}
Output:"""

def build_prompt(src, mt):
    return AUTOMQM_USER.format(src=src if src else "(empty)", mt=mt)

def generate(tokenizer, model, user_text, max_new=500):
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

def parse_v3(text):
    """
    Return (final_score, overall_score, errors).
    final_score combines overall judgment + error-based penalty.
    """
    if not text:
        return None, None, []

    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)

    # Try full JSON parse
    obj = None
    try:
        obj = json.loads(text.strip())
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                pass

    if not isinstance(obj, dict):
        return None, None, []

    overall = obj.get("overall_score")
    errors  = obj.get("errors", [])
    if not isinstance(errors, list):
        errors = []

    # Validate overall score
    if not isinstance(overall, (int, float)) or not (0 <= overall <= 100):
        overall = None

    # Compute error-based score
    penalty = 0
    for e in errors:
        if isinstance(e, dict):
            sev = str(e.get("severity", "minor")).lower()
            penalty += SEV_WEIGHT.get(sev, 1)
    penalty = min(penalty, 100)
    err_score = max(0, 100 - penalty)

    # Final score: trust the MINIMUM of overall judgment and error-based score.
    # This catches the failure mode:
    #   - If Qwen returns overall=5 but errors=[], we don't silently return 100.
    #   - If Qwen returns overall=100 but somehow lists critical errors, also safe.
    if overall is None:
        final = err_score
    else:
        final = min(overall, err_score)

    return final, overall, errors

def score_automqm_v3(tokenizer, model, pairs, label):
    finals, overalls, errs_list, raws = [], [], [], []
    print(f"\n[AutoMQM v3] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        raw = generate(tokenizer, model, build_prompt(s, m))
        final, overall, errs = parse_v3(raw)
        finals.append(final)
        overalls.append(overall)
        errs_list.append(json.dumps(errs, ensure_ascii=False))
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            parsed = sum(1 for v in finals if v is not None)
            print(f"  {i+1}/{len(pairs)}  parsed={parsed}")
    return finals, overalls, errs_list, raws

def safe_mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float("nan")

def safe_r(x, y):
    p = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(p) < 3: return float("nan")
    xs = np.array([q[0] for q in p]); ys = np.array([q[1] for q in p])
    if np.std(xs) == 0 or np.std(ys) == 0: return float("nan")
    return pearsonr(xs, ys)[0]

def report(A, B, C, D, R, E):
    print(f"\n{'='*70}")
    print("AutoMQM v3 SMART vs DUMB TEST  (Qwen2.5-7B-Instruct)")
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
    if drop_rnd < 2 and drop_emp < 2:
        print(">> Model likely IGNORES source OR gives inflated scores under adversarial input")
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

def main():
    print("Loading Qwen2.5-7B-Instruct...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    df = pd.read_csv("scores/qwen_llm_judge.csv")  # reuse existing file, add new cols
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

    out_csv = "scores/qwen_llm_judge.csv"

    A, A_ov, A_err, A_raw = score_automqm_v3(tokenizer, model, pairs_A, "QE_A")
    df["automqm_v3_A"] = A; df["automqm_v3_A_overall"] = A_ov
    df["automqm_v3_A_errors"] = A_err; df["automqm_v3_A_raw"] = A_raw
    df.to_csv(out_csv, index=False)

    B, B_ov, B_err, B_raw = score_automqm_v3(tokenizer, model, pairs_B, "QE_B")
    df["automqm_v3_B"] = B; df["automqm_v3_B_overall"] = B_ov
    df["automqm_v3_B_errors"] = B_err; df["automqm_v3_B_raw"] = B_raw
    df.to_csv(out_csv, index=False)

    C, C_ov, _, _ = score_automqm_v3(tokenizer, model, pairs_C, "QE_C")
    df["automqm_v3_C"] = C; df["automqm_v3_C_overall"] = C_ov
    df.to_csv(out_csv, index=False)

    D, D_ov, _, _ = score_automqm_v3(tokenizer, model, pairs_D, "QE_D")
    df["automqm_v3_D"] = D; df["automqm_v3_D_overall"] = D_ov
    df.to_csv(out_csv, index=False)

    R, R_ov, _, R_raw = score_automqm_v3(tokenizer, model, pairs_R, "QE_random")
    df["automqm_v3_random"] = R; df["automqm_v3_random_overall"] = R_ov
    df["automqm_v3_random_raw"] = R_raw
    df.to_csv(out_csv, index=False)

    E, E_ov, _, E_raw = score_automqm_v3(tokenizer, model, pairs_E, "QE_empty")
    df["automqm_v3_empty"] = E; df["automqm_v3_empty_overall"] = E_ov
    df["automqm_v3_empty_raw"] = E_raw
    df.to_csv(out_csv, index=False)

    report(A, B, C, D, R, E)
    print(f"\nSaved to {out_csv}")

if __name__ == "__main__":
    main()
