"""
Reference-based metrics: BERTScore + BLEURT.

Same setup as the classical script:
  - Compute each metric on (gt, mt_broken) and (gt, mt_clean)
  - Mean drop, Pearson correlation, per-punct_type breakdown
"""
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr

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
        print(f"Pearson r(broken, clean) = {r:.4f}")

    if "punct_type" in df.columns:
        print("\n--- Per-punctuation-type breakdown ---")
        rows = []
        for ptype in sorted(df["punct_type"].unique()):
            mask = (df["punct_type"] == ptype).values
            n = int(mask.sum())
            if n == 0: continue
            rows.append((ptype, n, broken[mask].mean(), clean[mask].mean(),
                         clean[mask].mean() - broken[mask].mean()))
        ptable = pd.DataFrame(rows,
            columns=["punct_type", "n", "broken_mean", "clean_mean", "drop"]
        ).round(4)
        print(ptable.to_string(index=False))

def score_bertscore(refs, hyps, device):
    from bert_score import BERTScorer
    print("\nLoading BERTScore (xlm-roberta-large, layer 17)...")
    scorer = BERTScorer(
        model_type="xlm-roberta-large",
        num_layers=17,
        lang="mr",
        device=device,
        rescale_with_baseline=False,
    )
    print("Scoring broken...")
    P_b, R_b, F_b = scorer.score(hyps[0], refs)
    print("Scoring clean...")
    P_c, R_c, F_c = scorer.score(hyps[1], refs)
    return F_b.cpu().numpy() * 100, F_c.cpu().numpy() * 100

def score_bleurt(refs, hyps, device):
    from bleurt_pytorch import BleurtConfig, BleurtForSequenceClassification, BleurtTokenizer
    print("\nLoading BLEURT-20...")
    tokenizer = BleurtTokenizer.from_pretrained("lucadiliello/BLEURT-20")
    model = BleurtForSequenceClassification.from_pretrained("lucadiliello/BLEURT-20").to(device)
    model.eval()

    def _score(refs_list, hyps_list, batch_size=8):
        scores = []
        with torch.no_grad():
            for i in range(0, len(refs_list), batch_size):
                r_batch = refs_list[i:i+batch_size]
                h_batch = hyps_list[i:i+batch_size]
                inputs = tokenizer(r_batch, h_batch, return_tensors="pt",
                                   padding=True, truncation=True, max_length=256).to(device)
                out = model(**inputs).logits.flatten().cpu().tolist()
                scores.extend(out)
        return np.array(scores)

    print("Scoring broken...")
    s_b = _score(refs, hyps[0])
    print("Scoring clean...")
    s_c = _score(refs, hyps[1])
    return s_b, s_c

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    refs       = df["gt"].tolist()
    mt_broken  = df["mt_broken"].tolist()
    mt_clean   = df["mt_clean"].tolist()

    out_df = df.copy()

    # BERTScore
    bs_b, bs_c = score_bertscore(refs, (mt_broken, mt_clean), device)
    out_df["bertscore_F1_broken"] = bs_b
    out_df["bertscore_F1_clean"]  = bs_c
    out_df.to_csv("scores/refbased_neural.csv", index=False)
    report("BERTScore (F1, x100)", bs_b, bs_c, df)

    # BLEURT
    bl_b, bl_c = score_bleurt(refs, (mt_broken, mt_clean), device)
    out_df["bleurt_broken"] = bl_b
    out_df["bleurt_clean"]  = bl_c
    out_df.to_csv("scores/refbased_neural.csv", index=False)
    report("BLEURT-20", bl_b, bl_c, df)

    # corpus-level summary
    print(f"\n{'='*70}")
    print("CORPUS-LEVEL SUMMARY")
    print(f"{'='*70}")
    summary = [
        ("BERTScore-F1", bs_b.mean(), bs_c.mean(), bs_c.mean() - bs_b.mean()),
        ("BLEURT-20",    bl_b.mean(), bl_c.mean(), bl_c.mean() - bl_b.mean()),
    ]
    s_df = pd.DataFrame(summary, columns=["metric", "broken", "clean", "drop"]).round(4)
    print(s_df.to_string(index=False))
    print("\nSaved to scores/refbased_neural.csv")

if __name__ == "__main__":
    main()
