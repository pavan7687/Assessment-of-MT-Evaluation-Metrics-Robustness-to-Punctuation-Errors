"""
Re-compute Pearson/Spearman/Kendall for LLM-judge CSVs,
properly handling NaN values that appear when AutoMQM fails to parse.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau
import os, sys

METRICS = [
    ("Qwen GEMBA (7B)",     "scores/synth_v095_qwen_gemba_smart.csv",     "qwen_gemba"),
    ("Qwen AutoMQM v3 (7B)","scores/synth_v095_qwen_automqm_smart.csv",   "qwen_automqm"),
    ("Qwen-14B AutoMQM v3", "scores/synth_v095_qwen14b_automqm_smart.csv","qwen14b_automqm"),
    ("Gemma GEMBA (9B)",    "scores/synth_v095_gemma_gemba_smart.csv",    "gemma_gemba"),
    ("Gemma AutoMQM v3",    "scores/synth_v095_gemma_automqm_smart.csv",  "gemma_automqm"),
]

def safe_corr(x, y):
    """Properly drop NaN pairs, not just None."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 3:
        return float("nan"), float("nan"), float("nan"), int(mask.sum())
    xs = x[mask]; ys = y[mask]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return float("nan"), float("nan"), float("nan"), int(mask.sum())
    return (pearsonr(xs, ys)[0],
            spearmanr(xs, ys)[0],
            kendalltau(xs, ys)[0],
            int(mask.sum()))

def main():
    for name, path, prefix in METRICS:
        if not os.path.exists(path):
            print(f"[SKIP] {name}: {path} not found (job not finished yet)")
            continue
        df = pd.read_csv(path)
        cols = {c: f"{prefix}_{c}" for c in ["A", "B", "C", "D", "random", "empty"]}

        missing = [c for c, col in cols.items() if col not in df.columns]
        if missing:
            print(f"[SKIP] {name}: conditions not complete yet: {missing}")
            continue

        def m(c):
            v = df[cols[c]].dropna()
            return float(v.mean()) if len(v) > 0 else float("nan")

        print(f"\n{'='*70}")
        print(f"{name}   (n={len(df)})")
        print('='*70)
        print(f"\n--- Mean Scores (dropping NaN) ---")
        for c in ["A","B","C","D","random","empty"]:
            v = df[cols[c]]
            print(f"QE_{c:7s}  mean={m(c):7.3f}   valid={v.notna().sum()}/{len(v)}")

        print(f"\n--- Correlations with QE_A (Pearson / Spearman / Kendall, valid_n) ---")
        A = df[cols["A"]].tolist()
        for comp in ["B","C","D","random","empty"]:
            X = df[cols[comp]].tolist()
            p,s,k,n = safe_corr(A, X)
            print(f"QE_A vs QE_{comp:8s}  P={p:7.4f}  S={s:7.4f}  K={k:7.4f}  n={n}")

        gt_higher = int(np.sum(
            (df[cols["B"]].notna() & df[cols["A"]].notna()) &
            (df[cols["B"]] >= df[cols["A"]])
        ))
        valid_AB = int((df[cols["A"]].notna() & df[cols["B"]].notna()).sum())
        print(f"\nIntent recovery: {gt_higher}/{valid_AB} = {gt_higher/max(valid_AB,1)*100:.1f}%")

if __name__ == "__main__":
    main()
