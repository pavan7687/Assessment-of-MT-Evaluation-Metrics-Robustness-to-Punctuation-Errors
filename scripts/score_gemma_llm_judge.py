"""
GEMBA + AutoMQM v3 smart-vs-dumb tests using Gemma-2-9B-Instruct.
Same prompts as Qwen runs for direct comparison.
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

MODEL_NAME = "google/gemma-2-9b-it"
SEV_WEIGHT = {"minor": 1, "major": 5, "critical": 10}

# ---------- Prompts ----------
GEMBA_PROMPT = """Score the following translation from English to Marathi on a continuous scale from 0 to 100, where a score of zero means "no meaning preserved" and a score of one hundred means "perfect meaning and grammar".

English source: {src}
Marathi translation: {mt}

Respond with a single integer score between 0 and 100 and nothing else."""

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

# ---------- Generation ----------
def generate(tokenizer, model, user_text, max_new=400):
    # Gemma uses single-turn user message (no system role in chat template)
    msgs = [{"role": "user", "content": user_text}]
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

# ---------- GEMBA ----------
def parse_gemba(text):
    if not text: return None
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m: return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None

def score_gemba(tokenizer, model, pairs, label):
    scores, raws = [], []
    print(f"\n[GEMBA] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        prompt = GEMBA_PROMPT.format(src=s if s else "(empty)", mt=m)
        raw = generate(tokenizer, model, prompt, max_new=16)
        scores.append(parse_gemba(raw))
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            print(f"  {i+1}/{len(pairs)}")
    return scores, raws

# ---------- AutoMQM v3 ----------
def parse_automqm_v3(text):
    if not text: return None, None, []
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    obj = None
    try:
        obj = json.loads(text.strip())
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try: obj = json.loads(m.group(0))
            except Exception: pass
    if not isinstance(obj, dict): return None, None, []
    overall = obj.get("overall_score")
    errors = obj.get("errors", [])
    if not isinstance(errors, list): errors = []
    if not isinstance(overall, (int, float)) or not (0 <= overall <= 100):
        overall = None
    penalty = 0
    for e in errors:
        if isinstance(e, dict):
            sev = str(e.get("severity", "minor")).lower()
            penalty += SEV_WEIGHT.get(sev, 1)
    penalty = min(penalty, 100)
    err_score = max(0, 100 - penalty)
    final = err_score if overall is None else min(overall, err_score)
    return final, overall, errors

def score_automqm(tokenizer, model, pairs, label):
    F, O, errs_list, raws = [], [], [], []
    print(f"\n[AutoMQM v3] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        raw = generate(tokenizer, model, AUTOMQM_USER.format(src=s if s else "(empty)", mt=m))
        f, o, errs = parse_automqm_v3(raw)
        F.append(f); O.append(o)
        errs_list.append(json.dumps(errs, ensure_ascii=False)); raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            p = sum(1 for v in F if v is not None)
            print(f"  {i+1}/{len(pairs)}  parsed={p}")
    return F, O, errs_list, raws

# ---------- Reporting ----------
def safe_mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float("nan")

def safe_r(x, y):
    p = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(p) < 3: return float("nan")
    xs = np.array([q[0] for q in p]); ys = np.array([q[1] for q in p])
    if np.std(xs) == 0 or np.std(ys) == 0: return float("nan")
    return pearsonr(xs, ys)[0]

def report(metric, A, B, C, D, R, E):
    print(f"\n{'='*70}")
    print(f"{metric} SMART vs DUMB  (Gemma-2-9B-it)")
    print(f"{'='*70}")
    valid = lambda x: sum(1 for v in x if v is not None)
    print(f"\nValid: A={valid(A)}, B={valid(B)}, C={valid(C)}, "
          f"D={valid(D)}, rand={valid(R)}, empty={valid(E)}")
    print("\n--- Mean Scores ---")
    print(f"QE_A: {safe_mean(A):.2f}  QE_B: {safe_mean(B):.2f}  QE_C: {safe_mean(C):.2f}")
    print(f"QE_D: {safe_mean(D):.2f}  QE_random: {safe_mean(R):.2f}  QE_empty: {safe_mean(E):.2f}")
    print("\n--- Pearson with QE_A ---")
    print(f"vs QE_C: {safe_r(A, C):.4f}  vs QE_B: {safe_r(A, B):.4f}")
    print(f"vs random: {safe_r(A, R):.4f}  vs empty: {safe_r(A, E):.4f}")
    drop_r = safe_mean(A) - safe_mean(R)
    drop_e = safe_mean(A) - safe_mean(E)
    print(f"\nDrop (random): {drop_r:.2f}   Drop (empty): {drop_e:.2f}")
    print(">> Model READS the source" if drop_r >= 2 else ">> Model does NOT read source clearly")
    print(f"\nQE_B={safe_mean(B):.2f}  QE_A={safe_mean(A):.2f}")
    print(">> SMART (recovers user intent)" if safe_mean(B) >= safe_mean(A) - 2 else ">> DUMB (surface matching)")
    gt_h = sum(1 for a, b in zip(A, B) if a is not None and b is not None and b >= a)
    v_ab = sum(1 for a, b in zip(A, B) if a is not None and b is not None)
    print(f"gt >= mt_broken: {gt_h}/{v_ab}")

# ---------- Main ----------
def main():
    print("Loading Gemma-2-9B-it...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"Loaded on {model.device}")

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    random_sources = df["sent_written"].tolist()
    random.shuffle(random_sources)
    for i in range(len(random_sources)):
        if random_sources[i] == df["sent_written"].iloc[i]:
            j = (i + 1) % len(random_sources)
            random_sources[i], random_sources[j] = random_sources[j], random_sources[i]

    pA = list(zip(df["sent_written"].tolist(), df["mt_broken"].tolist()))
    pB = list(zip(df["sent_written"].tolist(), df["gt"].tolist()))
    pC = list(zip(df["sent_meant"].tolist(),   df["mt_broken"].tolist()))
    pD = list(zip(df["sent_meant"].tolist(),   df["gt"].tolist()))
    pR = list(zip(random_sources,              df["mt_broken"].tolist()))
    pE = list(zip([""] * len(df),              df["mt_broken"].tolist()))

    out_csv = "scores/gemma_llm_judge.csv"

    # ===== GEMBA =====
    gA, gA_raw = score_gemba(tokenizer, model, pA, "QE_A")
    df["gemma_gemba_A"] = gA; df["gemma_gemba_A_raw"] = gA_raw
    df.to_csv(out_csv, index=False)
    gB, gB_raw = score_gemba(tokenizer, model, pB, "QE_B")
    df["gemma_gemba_B"] = gB; df["gemma_gemba_B_raw"] = gB_raw
    df.to_csv(out_csv, index=False)
    gC, _ = score_gemba(tokenizer, model, pC, "QE_C")
    df["gemma_gemba_C"] = gC; df.to_csv(out_csv, index=False)
    gD, _ = score_gemba(tokenizer, model, pD, "QE_D")
    df["gemma_gemba_D"] = gD; df.to_csv(out_csv, index=False)
    gR, _ = score_gemba(tokenizer, model, pR, "QE_random")
    df["gemma_gemba_random"] = gR; df.to_csv(out_csv, index=False)
    gE, _ = score_gemba(tokenizer, model, pE, "QE_empty")
    df["gemma_gemba_empty"] = gE; df.to_csv(out_csv, index=False)

    report("GEMBA", gA, gB, gC, gD, gR, gE)

    # ===== AutoMQM v3 =====
    aA, aA_ov, aA_err, aA_raw = score_automqm(tokenizer, model, pA, "QE_A")
    df["gemma_mqm_A"] = aA; df["gemma_mqm_A_overall"] = aA_ov
    df["gemma_mqm_A_errors"] = aA_err; df["gemma_mqm_A_raw"] = aA_raw
    df.to_csv(out_csv, index=False)

    aB, aB_ov, aB_err, aB_raw = score_automqm(tokenizer, model, pB, "QE_B")
    df["gemma_mqm_B"] = aB; df["gemma_mqm_B_overall"] = aB_ov
    df["gemma_mqm_B_errors"] = aB_err; df["gemma_mqm_B_raw"] = aB_raw
    df.to_csv(out_csv, index=False)

    aC, aC_ov, _, _ = score_automqm(tokenizer, model, pC, "QE_C")
    df["gemma_mqm_C"] = aC; df["gemma_mqm_C_overall"] = aC_ov
    df.to_csv(out_csv, index=False)

    aD, aD_ov, _, _ = score_automqm(tokenizer, model, pD, "QE_D")
    df["gemma_mqm_D"] = aD; df["gemma_mqm_D_overall"] = aD_ov
    df.to_csv(out_csv, index=False)

    aR, aR_ov, _, aR_raw = score_automqm(tokenizer, model, pR, "QE_random")
    df["gemma_mqm_random"] = aR; df["gemma_mqm_random_overall"] = aR_ov
    df["gemma_mqm_random_raw"] = aR_raw
    df.to_csv(out_csv, index=False)

    aE, aE_ov, _, aE_raw = score_automqm(tokenizer, model, pE, "QE_empty")
    df["gemma_mqm_empty"] = aE; df["gemma_mqm_empty_overall"] = aE_ov
    df["gemma_mqm_empty_raw"] = aE_raw
    df.to_csv(out_csv, index=False)

    report("AutoMQM v3", aA, aB, aC, aD, aR, aE)

    print(f"\nSaved to {out_csv}")

if __name__ == "__main__":
    main()
