"""
Reference-based classical metrics (BLEU, spBLEU, chrF++, TER, METEOR)
on synthetic data with REAL Samanantar gt.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau
import sacrebleu
from nltk.translate.meteor_score import meteor_score

DATA = "data/synthetic_v095_realgt.csv"

def per_sentence(refs, hyps, name):
    out = []
    for r, h in zip(refs, hyps):
        if name == "BLEU":
            s = sacrebleu.sentence_bleu(h, [r]).score
        elif name == "spBLEU":
            s = sacrebleu.sentence_bleu(h, [r], tokenize="flores200").score
        elif name == "chrF++":
            s = sacrebleu.sentence_chrf(h, [r], word_order=2).score
        elif name == "TER":
            s = -sacrebleu.sentence_ter(h, [r]).score  # flip
        elif name == "METEOR":
            try: s = meteor_score([r.split()], h.split()) * 100
            except: s = 0.0
        out.append(s)
    return np.array(out)

def safe_corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), float("nan")
    return pearsonr(x, y)[0], spearmanr(x, y)[0], kendalltau(x, y)[0]

def main():
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} rows from {DATA}")
    refs = df["gt"].tolist()
    mt_b = df["mt_broken"].tolist()
    mt_c = df["mt_clean"].tolist()

    out_df = df.copy()
    summary = []

    for m in ["BLEU", "spBLEU", "chrF++", "TER", "METEOR"]:
        print(f"\nComputing {m}...")
        b = per_sentence(refs, mt_b, m)
        c = per_sentence(refs, mt_c, m)
        col = m.replace("++", "pp").lower()
        out_df[f"{col}_broken"] = b
        out_df[f"{col}_clean"]  = c
        p, s, k = safe_corr(b, c)
        summary.append((m, b.mean(), c.mean(), c.mean()-b.mean(), p, s, k))
        print(f"  broken={b.mean():.4f}  clean={c.mean():.4f}  drop={c.mean()-b.mean():.4f}")
        print(f"  P={p:.4f}  S={s:.4f}  K={k:.4f}")

    out_df.to_csv("scores/synth_realgt_refbased_classical.csv", index=False)

    print(f"\n{'='*80}")
    print("SUMMARY (synthetic data, real Samanantar gt)")
    print('='*80)
    sdf = pd.DataFrame(summary, columns=["metric","broken","clean","drop","pearson","spearman","kendall"]).round(4)
    print(sdf.to_string(index=False))
    print(f"\nSaved to scores/synth_realgt_refbased_classical.csv")

if __name__ == "__main__":
    main()
