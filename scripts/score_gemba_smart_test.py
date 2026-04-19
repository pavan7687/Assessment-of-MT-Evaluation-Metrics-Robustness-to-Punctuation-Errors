"""
GEMBA (LLM-as-Judge) smart vs dumb test using Gemini.
Hard-paced at 12 RPM to stay under free-tier 15 RPM limit.
"""
import os
import re
import time
import random
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from google import genai

MODEL = "gemini-2.5-flash-lite"
MIN_GAP_SECONDS = 5.0   # 12 RPM hard cap
MAX_RETRIES = 4

GEMBA_PROMPT = """Score the following translation from English to Marathi on a continuous scale from 0 to 100, where a score of zero means "no meaning preserved" and a score of one hundred means "perfect meaning and grammar".

English source: {src}
Marathi translation: {mt}

Respond with a single integer score between 0 and 100 and nothing else."""

_last_call = [0.0]

def pace():
    """Block until MIN_GAP_SECONDS have passed since the last call."""
    elapsed = time.time() - _last_call[0]
    if elapsed < MIN_GAP_SECONDS:
        time.sleep(MIN_GAP_SECONDS - elapsed)
    _last_call[0] = time.time()

def extract_score(text):
    if not text:
        return None
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m:
        return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None

def call_gemini(client, src, mt):
    prompt = GEMBA_PROMPT.format(src=src if src else "(empty)", mt=mt)
    for attempt in range(MAX_RETRIES):
        pace()
        try:
            resp = client.models.generate_content(model=MODEL, contents=prompt)
            score = extract_score(resp.text)
            if score is not None:
                return score, resp.text.strip()
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                wait = 30
                print(f"  rate limit hit despite pacing, sleeping {wait}s...")
                time.sleep(wait)
            elif "503" in err or "UNAVAILABLE" in err:
                wait = 10
                print(f"  503, sleeping {wait}s...")
                time.sleep(wait)
            else:
                print(f"  error: {err[:120]}")
                time.sleep(3)
    return None, "FAILED"

def score_pairs(client, pairs, label):
    scores, raws = [], []
    print(f"\n--- {label} ({len(pairs)} pairs) ---")
    for i, (s, m) in enumerate(pairs):
        sc, raw = call_gemini(client, s, m)
        scores.append(sc)
        raws.append(raw)
        if (i+1) % 10 == 0 or i == len(pairs)-1:
            print(f"  {i+1}/{len(pairs)}")
    return scores, raws

def main():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")
    print(f"Model: {MODEL}, pacing {MIN_GAP_SECONDS}s/call (~{60/MIN_GAP_SECONDS:.0f} RPM)")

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

    total_calls = 6 * 54
    est_minutes = (total_calls * MIN_GAP_SECONDS) / 60
    print(f"Total calls: {total_calls}, estimated time: ~{est_minutes:.0f} minutes\n")

    A, Ar = score_pairs(client, pairs_A, "QE_A  broken_src + mt_broken")
    # checkpoint after each condition
    df["gemba_A"] = A; df["gemba_A_raw"] = Ar
    df.to_csv("scores/gemba_smart_test.csv", index=False)

    B, Br = score_pairs(client, pairs_B, "QE_B  broken_src + gt")
    df["gemba_B"] = B; df["gemba_B_raw"] = Br
    df.to_csv("scores/gemba_smart_test.csv", index=False)

    C, Cr = score_pairs(client, pairs_C, "QE_C  clean_src + mt_broken")
    df["gemba_C"] = C
    df.to_csv("scores/gemba_smart_test.csv", index=False)

    D, Dr = score_pairs(client, pairs_D, "QE_D  clean_src + gt")
    df["gemba_D"] = D
    df.to_csv("scores/gemba_smart_test.csv", index=False)

    R, Rr = score_pairs(client, pairs_R, "QE_random  random_src + mt_broken")
    df["gemba_random"] = R
    df.to_csv("scores/gemba_smart_test.csv", index=False)

    E, Er = score_pairs(client, pairs_E, "QE_empty  empty_src + mt_broken")
    df["gemba_empty"] = E
    df.to_csv("scores/gemba_smart_test.csv", index=False)

    # stats
    def clean_pair(x, y):
        p = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
        if not p: return np.array([]), np.array([])
        return np.array([q[0] for q in p]), np.array([q[1] for q in p])

    A_np = np.array([v for v in A if v is not None])
    B_np = np.array([v for v in B if v is not None])
    C_np = np.array([v for v in C if v is not None])
    D_np = np.array([v for v in D if v is not None])
    R_np = np.array([v for v in R if v is not None])
    E_np = np.array([v for v in E if v is not None])

    def safe_mean(x):
        return float(np.mean(x)) if len(x) > 0 else float("nan")
    def safe_r(x, y):
        if len(x) < 3: return float("nan")
        if np.std(x) == 0 or np.std(y) == 0: return float("nan")
        return pearsonr(x, y)[0]

    print(f"\n{'='*70}")
    print("GEMBA (Gemini 2.5 Flash-Lite) SMART vs DUMB TEST")
    print(f"{'='*70}")
    print(f"\nValid scores: A={len(A_np)}, B={len(B_np)}, C={len(C_np)}, "
          f"D={len(D_np)}, rand={len(R_np)}, empty={len(E_np)}")

    print(f"\n--- Mean Scores (0-100) ---")
    print(f"QE_A (broken_src + mt_broken):   {safe_mean(A_np):.2f}")
    print(f"QE_B (broken_src + gt):          {safe_mean(B_np):.2f}")
    print(f"QE_C (clean_src + mt_broken):    {safe_mean(C_np):.2f}")
    print(f"QE_D (clean_src + gt):           {safe_mean(D_np):.2f}")
    print(f"QE_random (random_src + mt):     {safe_mean(R_np):.2f}")
    print(f"QE_empty (empty_src + mt):       {safe_mean(E_np):.2f}")

    ac_x, ac_y = clean_pair(A, C)
    ab_x, ab_y = clean_pair(A, B)
    ar_x, ar_y = clean_pair(A, R)
    ae_x, ae_y = clean_pair(A, E)

    print(f"\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {safe_r(ac_x, ac_y):.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {safe_r(ab_x, ab_y):.4f}")
    print(f"QE_A vs QE_random (vs random src):     {safe_r(ar_x, ar_y):.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {safe_r(ae_x, ae_y):.4f}")

    drop_rnd = safe_mean(A_np) - safe_mean(R_np)
    drop_emp = safe_mean(A_np) - safe_mean(E_np)
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_rnd:.2f}")
    print(f"Score drop with empty source:  {drop_emp:.2f}")
    if abs(drop_rnd) < 2 and abs(drop_emp) < 2:
        print(">> Model likely IGNORES source")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B mean: {safe_mean(B_np):.2f}   QE_A mean: {safe_mean(A_np):.2f}")
    if safe_mean(B_np) >= safe_mean(A_np) - 2:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    gt_higher = sum(1 for a, b in zip(A, B) if a is not None and b is not None and b >= a)
    valid_AB = sum(1 for a, b in zip(A, B) if a is not None and b is not None)
    print(f"Sentences where gt >= mt_broken: {gt_higher}/{valid_AB}")

    print(f"\nScores saved to scores/gemba_smart_test.csv")

if __name__ == "__main__":
    main()
