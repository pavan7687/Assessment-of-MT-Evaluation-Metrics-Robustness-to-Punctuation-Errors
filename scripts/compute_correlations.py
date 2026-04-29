"""
Compute Pearson, Spearman, Kendall for all QE metrics — final version.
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
    ("CometKiwi-22", "scores/cometkiwi_smart_test.csv",
     {"A": "QE_A_broken_src_broken_mt", "B": "QE_B_broken_src_gt",
      "C": "QE_C_clean_src_broken_mt", "D": "QE_D_clean_src_gt",
      "random": "QE_random_src_broken_mt", "empty": "QE_empty_src_broken_mt"}),
    ("CometKiwi-23-XL", "scores/cometkiwi23xl_smart_test.csv",
     {"A": "ckiwi23xl_A", "B": "ckiwi23xl_B", "C": "ckiwi23xl_C",
      "D": "ckiwi23xl_D", "random": "ckiwi23xl_random", "empty": "ckiwi23xl_empty"}),
    ("CometKiwi-23-XXL", "scores/cometkiwi23xxl_smart_test.csv",
     {"A": "ckiwi23xxl_A", "B": "ckiwi23xxl_B", "C": "ckiwi23xxl_C",
      "D": "ckiwi23xxl_D", "random": "ckiwi23xxl_random", "empty": "ckiwi23xxl_empty"}),
    ("xCOMET-XL (QE)", "scores/xcomet_smart_test.csv",
     {"A": "xcomet_A", "B": "xcomet_B", "C": "xcomet_C",
      "D": "xcomet_D", "random": "xcomet_random", "empty": "xcomet_empty"}),
    ("MonoTransQuest", "scores/transquest_smart_test.csv",
     {"A": "mono_A", "B": "mono_B", "C": "mono_C",
      "D": "mono_D", "random": "mono_random", "empty": "mono_empty"}),
    ("SiameseTransQuest", "scores/transquest_smart_test.csv",
     {"A": "siam_A", "B": "siam_B", "C": "siam_C",
      "D": "siam_D", "random": "siam_random", "empty": "siam_empty"}),
    ("LaBSE", "scores/labse_smart_test.csv",
     {"A": "labse_A", "B": "labse_B", "C": "labse_C",
      "D": "labse_D", "random": "labse_random", "empty": "labse_empty"}),
    ("BARTScore", "scores/bartscore_smart_test.csv",
     {"A": "bart_A", "B": "bart_B", "C": "bart_C",
      "D": "bart_D", "random": "bart_random", "empty": "bart_empty"}),
    ("YiSi-2", "scores/yisi2_smart_test.csv",
     {"A": "yisi2_A", "B": "yisi2_B", "C": "yisi2_C",
      "D": "yisi2_D", "random": "yisi2_random", "empty": "yisi2_empty"}),
    ("Qwen GEMBA", "scores/qwen_llm_judge.csv",
     {"A": "gemba_A", "B": "gemba_B", "C": "gemba_C",
      "D": "gemba_D", "random": "gemba_random", "empty": "gemba_empty"}),
    ("Qwen-7B AutoMQM v3", "scores/qwen_llm_judge.csv",
     {"A": "automqm_v3_A", "B": "automqm_v3_B", "C": "automqm_v3_C",
      "D": "automqm_v3_D", "random": "automqm_v3_random", "empty": "automqm_v3_empty"}),
    ("Qwen-14B AutoMQM v3", "scores/qwen_llm_judge.csv",
     {"A": "automqm_14b_A", "B": "automqm_14b_B", "C": "automqm_14b_C",
      "D": "automqm_14b_D", "random": "automqm_14b_random", "empty": "automqm_14b_empty"}),
    ("Gemma GEMBA", "scores/gemma_llm_judge.csv",
     {"A": "gemma_gemba_A", "B": "gemma_gemba_B", "C": "gemma_gemba_C",
      "D": "gemma_gemba_D", "random": "gemma_gemba_random", "empty": "gemma_gemba_empty"}),
    ("Gemma AutoMQM v3", "scores/gemma_llm_judge.csv",
     {"A": "gemma_mqm_A", "B": "gemma_mqm_B", "C": "gemma_mqm_C",
      "D": "gemma_mqm_D", "random": "gemma_mqm_random", "empty": "gemma_mqm_empty"}),
]

def load_condition(df, col):
    if col not in df.columns: return None
    vals = df[col].tolist()
    out = []
    for v in vals:
        if v is None: out.append(None)
        else:
            try:
                f = float(v)
                out.append(None if np.isnan(f) else f)
            except Exception:
                out.append(None)
    return out

def main():
    rows = []
    for name, path, cols in METRICS:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[SKIP] {name}: {e}")
            continue
        A = load_condition(df, cols["A"])
        if A is None:
            print(f"[SKIP] {name}: column {cols['A']} missing")
            continue
        for comp in ["B", "C", "D", "random", "empty"]:
            X = load_condition(df, cols[comp])
            if X is None:
                p = s = k = float("nan")
            else:
                p, s, k = safe_corr(A, X)
            rows.append({
                "metric": name,
                "comparison": f"A vs {comp}",
                "pearson": p, "spearman": s, "kendall": k,
            })

    out = pd.DataFrame(rows).round(4)
    out.to_csv("scores/correlations_all_qe.csv", index=False)

    print(f"\n{'='*90}")
    print("CORRELATIONS (Pearson / Spearman / Kendall) - all QE metrics")
    print(f"{'='*90}")

    for comp in ["A vs B", "A vs C", "A vs D", "A vs random", "A vs empty"]:
        print(f"\n>>> {comp}")
        sub = out[out["comparison"] == comp][["metric", "pearson", "spearman", "kendall"]]
        print(sub.to_string(index=False))

    print(f"\n\nTotal: {len(out)} rows = {len(out)//5} metrics x 5 comparisons")

if __name__ == "__main__":
    main()
