"""
Aggregate full smart-vs-dumb results for all real-gt synthetic experiments.
"""
import pandas as pd
import numpy as np
import os
from scipy.stats import pearsonr, spearmanr, kendalltau

METRICS = [
    ("CometKiwi-22",      "scores/synth_v095_realgt_ckiwi22_smart.csv",     "ckiwi22"),
    ("CometKiwi-23-XL",   "scores/synth_v095_realgt_ckiwi23xl_smart.csv",   "ckiwi23xl"),
    ("CometKiwi-23-XXL",  "scores/synth_v095_realgt_ckiwi23xxl_smart.csv",  "ckiwi23xxl"),
    ("xCOMET-XL (QE)",    "scores/synth_v095_realgt_xcomet_smart.csv",      "xcomet"),
    ("MonoTransQuest",    "scores/synth_v095_realgt_monotq_smart.csv",      "monotq"),
    ("SiameseTransQuest", "scores/synth_v095_realgt_siametq_smart.csv",     "siametq"),
    ("LaBSE",             "scores/synth_v095_realgt_labse_smart.csv",       "labse"),
    ("BARTScore",         "scores/synth_v095_realgt_bart_smart.csv",        "bart"),
    ("YiSi-2",            "scores/synth_v095_realgt_yisi2_smart.csv",       "yisi2"),
    ("Qwen GEMBA (7B)",   "scores/synth_v095_realgt_qwen_gemba_smart.csv",  "qwen_gemba"),
    ("Qwen AutoMQM (7B)", "scores/synth_v095_realgt_qwen_automqm_smart.csv","qwen_automqm"),
    ("Qwen-14B AutoMQM",  "scores/synth_v095_realgt_qwen14b_automqm_smart.csv","qwen14b_automqm"),
    ("Gemma GEMBA (9B)",  "scores/synth_v095_realgt_gemma_gemba_smart.csv", "gemma_gemba"),
    ("Gemma AutoMQM",     "scores/synth_v095_realgt_gemma_automqm_smart.csv","gemma_automqm"),
]

CONDS = ["A", "B", "C", "D", "random", "empty"]

def safe_corr(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 3: return float("nan"), float("nan"), float("nan"), 0
    xs = x[mask]; ys = y[mask]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return float("nan"), float("nan"), float("nan"), int(mask.sum())
    return pearsonr(xs, ys)[0], spearmanr(xs, ys)[0], kendalltau(xs, ys)[0], int(mask.sum())

for name, path, prefix in METRICS:
    if not os.path.exists(path):
        print(f"\n[NOT FOUND] {name}: {path}")
        continue
    df = pd.read_csv(path)
    cols = {c: f"{prefix}_{c}" for c in CONDS}
    missing = [c for c, col in cols.items() if col not in df.columns]
    if missing:
        print(f"\n[INCOMPLETE] {name}: missing {missing}")
        continue

    def m(c):
        v = df[cols[c]].dropna()
        return float(v.mean()) if len(v) > 0 else float("nan")

    print(f"\n{'='*72}")
    print(f"  {name}   (n={len(df)})")
    print('='*72)

    print("\n--- Mean Scores ---")
    for c in CONDS:
        v = df[cols[c]]
        print(f"  QE_{c:7s}  mean={m(c):8.4f}   valid={v.notna().sum()}/{len(v)}")

    A = df[cols["A"]].tolist()
    print("\n--- Correlations with QE_A (Pearson / Spearman / Kendall, n) ---")
    for comp in ["B", "C", "D", "random", "empty"]:
        X = df[cols[comp]].tolist()
        p, s, k, n = safe_corr(A, X)
        print(f"  QE_A vs QE_{comp:8s}  P={p:7.4f}  S={s:7.4f}  K={k:7.4f}  n={n}")

    drop_r = m("A") - m("random")
    drop_e = m("A") - m("empty")
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"  Score drop with random source: {drop_r:.4f}")
    print(f"  Score drop with empty source:  {drop_e:.4f}")

    a_mean = m("A"); b_mean = m("B")
    tol = max(0.02, abs(a_mean) * 0.02)
    smart = b_mean >= a_mean - tol
    print(f"\n  QE_B mean: {b_mean:.4f}   QE_A mean: {a_mean:.4f}")
    print(f"  Verdict: {'SMART (recovers intent)' if smart else 'DUMB (surface matching)'}")

    valid_AB = (df[cols["A"]].notna() & df[cols["B"]].notna()).sum()
    gt_higher = ((df[cols["A"]].notna() & df[cols["B"]].notna()) &
                 (df[cols["B"]] >= df[cols["A"]])).sum()
    pct = 100 * gt_higher / max(valid_AB, 1)
    print(f"  Intent recovery: {gt_higher}/{valid_AB} = {pct:.1f}%")

print(f"\n{'='*72}\nALL DONE\n{'='*72}")
