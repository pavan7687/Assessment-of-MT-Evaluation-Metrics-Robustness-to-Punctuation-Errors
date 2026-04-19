"""
AutoMQM v3 with Qwen2.5-14B-Instruct.
Same prompt as 7B v3, bigger model for cleaner cross-lingual reasoning.
"""
import os, re, json, random
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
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
        {"role": "user", "content": user_text},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

def parse_v3(text):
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

def score(tokenizer, model, pairs, label):
    F, O, E, R = [], [], [], []
    print(f"\n[14B v3] {label} ({len(pairs)} pairs)")
    for i, (s, m) in enumerate(pairs):
        raw = generate(tokenizer, model, build_prompt(s, m))
        f, o, errs = parse_v3(raw)
        F.append(f); O.append(o)
        E.append(json.dumps(errs, ensure_ascii=False)); R.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            p = sum(1 for v in F if v is not None)
            print(f"  {i+1}/{len(pairs)}  parsed={p}")
    return F, O, E, R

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
    print("AutoMQM v3 (Qwen2.5-14B-Instruct) SMART vs DUMB")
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
    print(">> Model READS the source" if drop_r >= 2 else ">> Model does NOT read source")
    print(f"\nQE_B={safe_mean(B):.2f}  QE_A={safe_mean(A):.2f}")
    print(">> SMART" if safe_mean(B) >= safe_mean(A) - 2 else ">> DUMB")
    gt_h = sum(1 for a, b in zip(A, B) if a is not None and b is not None and b >= a)
    v_ab = sum(1 for a, b in zip(A, B) if a is not None and b is not None)
    print(f"gt >= mt_broken: {gt_h}/{v_ab}")

def main():
    print("Loading Qwen2.5-14B-Instruct...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    df = pd.read_csv("scores/qwen_llm_judge.csv")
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

    out_csv = "scores/qwen_llm_judge.csv"

    A, A_ov, A_err, A_raw = score(tokenizer, model, pA, "QE_A")
    df["automqm_14b_A"] = A; df["automqm_14b_A_overall"] = A_ov
    df["automqm_14b_A_errors"] = A_err; df["automqm_14b_A_raw"] = A_raw
    df.to_csv(out_csv, index=False)

    B, B_ov, B_err, B_raw = score(tokenizer, model, pB, "QE_B")
    df["automqm_14b_B"] = B; df["automqm_14b_B_overall"] = B_ov
    df["automqm_14b_B_errors"] = B_err; df["automqm_14b_B_raw"] = B_raw
    df.to_csv(out_csv, index=False)

    C, C_ov, _, _ = score(tokenizer, model, pC, "QE_C")
    df["automqm_14b_C"] = C; df["automqm_14b_C_overall"] = C_ov
    df.to_csv(out_csv, index=False)

    D, D_ov, _, _ = score(tokenizer, model, pD, "QE_D")
    df["automqm_14b_D"] = D; df["automqm_14b_D_overall"] = D_ov
    df.to_csv(out_csv, index=False)

    R, R_ov, _, R_raw = score(tokenizer, model, pR, "QE_random")
    df["automqm_14b_random"] = R; df["automqm_14b_random_overall"] = R_ov
    df["automqm_14b_random_raw"] = R_raw
    df.to_csv(out_csv, index=False)

    E, E_ov, _, E_raw = score(tokenizer, model, pE, "QE_empty")
    df["automqm_14b_empty"] = E; df["automqm_14b_empty_overall"] = E_ov
    df["automqm_14b_empty_raw"] = E_raw
    df.to_csv(out_csv, index=False)

    report(A, B, C, D, R, E)
    print(f"\nSaved to {out_csv}")

if __name__ == "__main__":
    main()
