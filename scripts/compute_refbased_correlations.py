"""
Compute Pearson, Spearman, Kendall correlations for reference-based metrics.
Correlates (gt, mt_broken) scores with (gt, mt_clean) scores per metric.

A high Spearman means the metric ranks sentences similarly regardless of whether
the source was broken or clean. A low Spearman means rankings shuffle.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau

def safe_corr(x, y):
    pairs = [(a, b) for a, b in zip(x, y)
             if a is not None and b is not None
             and not (isinstance(a, float) and np.isnan(a))
             and not (isinstance(b, float) and np.isnan(b))]
    if len(pairs) < 3:
        return (float("nan"),) * 3
    xs = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    if np.std(xs) == 0 or np.std(ys) == 0:
        return (float("nan"),) * 3
    return pearsonr(xs, ys)[0], spearmanr(xs, ys)[0], kendalltau(xs, ys)[0]

METRICS = [
    ("BLEU",          "scores/refbased_classical.csv", "bleu_broken",         "bleu_clean"),
    ("spBLEU",        "scores/refbased_classical.csv", "spbleu_broken",       "spbleu_clean"),
    ("chrF++",        "scores/refbased_classical.csv", "chrfpp_broken",       "chrfpp_clean"),
    ("TER (flipped)", "scores/refbased_classical.csv", "ter_broken",          "ter_clean"),
    ("METEOR",        "scores/refbased_classical.csv", "meteor_broken",       "meteor_clean"),
    ("BERTScore-F1",  "scores/refbased_neural.csv",    "bertscore_F1_broken", "bertscore_F1_clean"),
    ("BLEURT-20",     "scores/refbased_neural.csv",    "bleurt_broken",       "bleurt_clean"),
    ("COMET-DA",      "scores/refbased_comet.csv",     "comet_broken",        "comet_clean"),
    ("xCOMET-XL-ref", "scores/refbased_comet.csv",     "xcomet_ref_broken",   "xcomet_ref_clean"),
    ("Indic-COMET",   "scores/indic_comet_scores.csv", "indic_comet_broken",  "indic_comet_clean"),
]

def load_col(df, col):
    if col not in df.columns: return None
    return df[col].tolist()

def main():
    rows = []
    for name, path, col_b, col_c in METRICS:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[SKIP] {name}: {e}")
            continue
        b = load_col(df, col_b)
        c = load_col(df, col_c)
        if b is None or c is None:
            print(f"[SKIP] {name}: columns not found")
            continue
        p, s, k = safe_corr(b, c)
        mean_b = np.nanmean([float(v) for v in b if v is not None])
        mean_c = np.nanmean([float(v) for v in c if v is not None])
        rows.append({
            "metric": name,
            "mean_broken": mean_b,
            "mean_clean":  mean_c,
            "drop":        mean_c - mean_b,
            "pearson":     p,
            "spearman":    s,
            "kendall":     k,
        })

    out = pd.DataFrame(rows).round(4)
    out.to_csv("scores/correlations_all_refbased.csv", index=False)

    print(f"\n{'='*100}")
    print("REFERENCE-BASED METRICS — broken vs clean MT correlation")
    print(f"{'='*100}")
    print(out.to_string(index=False))
    print(f"\n\nTotal metrics: {len(out)}")
    print(f"Saved to scores/correlations_all_refbased.csv")
    print("\nInterpretation:")
    print("  - drop > 0: broken source produces worse MT (expected)")
    print("  - high Spearman: metric ranks sentences similarly whether source was broken or clean")
    print("  - low Spearman: metric reshuffles rankings based on source quality (more sensitive)")

if __name__ == "__main__":
    main()
