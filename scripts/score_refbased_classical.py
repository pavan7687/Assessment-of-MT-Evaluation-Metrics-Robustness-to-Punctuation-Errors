"""
Reference-based classical metrics: BLEU, spBLEU, chrF++, TER, METEOR.

For each metric, we compare two MT outputs against the same human reference (gt):
  - mt_broken: M2M100 translation of the broken source (sent_written)
  - mt_clean:  M2M100 translation of the clean source (sent_meant)

Question: Does broken source produce worse translations?
Output: per-sentence scores, mean drop, Pearson correlation, per-punct_type breakdown.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import sacrebleu
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize

def per_sentence_scores(refs, hyps, metric_name):
    """Return per-sentence scores for the chosen metric."""
    scores = []
    for r, h in zip(refs, hyps):
        if metric_name == "BLEU":
            # sentence-level BLEU
            s = sacrebleu.sentence_bleu(h, [r]).score
        elif metric_name == "spBLEU":
            # spBLEU = BLEU with FLORES-200 SentencePiece tokenizer
            s = sacrebleu.sentence_bleu(h, [r], tokenize="flores200").score
        elif metric_name == "chrF++":
            # chrF++ = chrF with word_order=2
            s = sacrebleu.sentence_chrf(h, [r], word_order=2).score
        elif metric_name == "TER":
            # TER (lower is better — we'll flip sign so higher=better for consistency)
            s = sacrebleu.sentence_ter(h, [r]).score
            s = -s   # flip
        elif metric_name == "METEOR":
            # METEOR: needs tokenized inputs (lists of tokens)
            try:
                s = meteor_score([r.split()], h.split()) * 100
            except Exception:
                s = 0.0
        scores.append(s)
    return np.array(scores)

def report(name, broken, clean, df):
    print(f"\n{'='*70}")
    print(f"{name}  (reference-based)")
    print(f"{'='*70}")
    print(f"\n--- Mean Scores ---")
    print(f"mt_broken vs gt:  {broken.mean():.4f}")
    print(f"mt_clean  vs gt:  {clean.mean():.4f}")
    drop = clean.mean() - broken.mean()
    print(f"Drop (clean - broken):  {drop:.4f}")
    if drop > 0:
        print(">> Broken source produced WORSE translations (expected)")
    elif drop < 0:
        print(">> Broken source produced BETTER translations (anomaly)")
    else:
        print(">> No difference")

    if np.std(broken) > 0 and np.std(clean) > 0:
        r, _ = pearsonr(broken, clean)
        print(f"\nPearson r(broken, clean) = {r:.4f}")
    else:
        print("\nPearson r: undefined (no variance)")

    # per-punct_type breakdown
    if "punct_type" in df.columns:
        print("\n--- Per-punctuation-type breakdown ---")
        out_rows = []
        for ptype in sorted(df["punct_type"].unique()):
            mask = (df["punct_type"] == ptype).values
            n = mask.sum()
            if n == 0:
                continue
            b_mean = broken[mask].mean()
            c_mean = clean[mask].mean()
            out_rows.append((ptype, n, b_mean, c_mean, c_mean - b_mean))
        ptable = pd.DataFrame(out_rows,
            columns=["punct_type", "n", "broken_mean", "clean_mean", "drop"]
        ).round(3)
        print(ptable.to_string(index=False))

def main():
    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    refs        = df["gt"].tolist()
    mts_broken  = df["mt_broken"].tolist()
    mts_clean   = df["mt_clean"].tolist()

    metrics = ["BLEU", "spBLEU", "chrF++", "TER", "METEOR"]

    out_df = df.copy()
    for m in metrics:
        print(f"\nComputing {m}...")
        broken = per_sentence_scores(refs, mts_broken, m)
        clean  = per_sentence_scores(refs, mts_clean,  m)
        col_b = f"{m.replace('++', 'pp').lower()}_broken"
        col_c = f"{m.replace('++', 'pp').lower()}_clean"
        out_df[col_b] = broken
        out_df[col_c] = clean
        report(m, broken, clean, df)

    out_df.to_csv("scores/refbased_classical.csv", index=False)
    print(f"\nAll scores saved to scores/refbased_classical.csv")

    # corpus-level summary
    print(f"\n{'='*70}")
    print("CORPUS-LEVEL SUMMARY (means)")
    print(f"{'='*70}")
    summary = []
    for m in metrics:
        col_b = f"{m.replace('++', 'pp').lower()}_broken"
        col_c = f"{m.replace('++', 'pp').lower()}_clean"
        summary.append((m, out_df[col_b].mean(), out_df[col_c].mean(),
                        out_df[col_c].mean() - out_df[col_b].mean()))
    s_df = pd.DataFrame(summary, columns=["metric", "broken", "clean", "drop"]).round(4)
    print(s_df.to_string(index=False))
    print("\n(Note: TER scores flipped to higher=better for consistency)")

if __name__ == "__main__":
    main()
