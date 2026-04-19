"""
Smart vs Dumb test for xCOMET-XL in QE mode (no reference).
"""
from comet import download_model, load_from_checkpoint
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import random

def main():
    print("Loading xCOMET-XL...")
    model_path = download_model("Unbabel/XCOMET-XL")
    model = load_from_checkpoint(model_path)
    print("Model loaded")

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    random_sources = df["sent_written"].tolist()
    random.shuffle(random_sources)
    for i in range(len(random_sources)):
        if random_sources[i] == df["sent_written"].iloc[i]:
            swap_idx = (i + 1) % len(random_sources)
            random_sources[i], random_sources[swap_idx] = random_sources[swap_idx], random_sources[i]

    # xCOMET in QE mode: pass src and mt, NO ref
    data_A = [{"src": row["sent_written"], "mt": row["mt_broken"]} for _, row in df.iterrows()]
    data_B = [{"src": row["sent_written"], "mt": row["gt"]} for _, row in df.iterrows()]
    data_C = [{"src": row["sent_meant"], "mt": row["mt_broken"]} for _, row in df.iterrows()]
    data_D = [{"src": row["sent_meant"], "mt": row["gt"]} for _, row in df.iterrows()]
    data_random = [{"src": random_sources[i], "mt": row["mt_broken"]} for i, (_, row) in enumerate(df.iterrows())]
    data_empty = [{"src": "empty", "mt": row["mt_broken"]} for _, row in df.iterrows()]

    print("\nScoring QE_A: broken_src + mt_broken...")
    out_A = model.predict(data_A, batch_size=4, gpus=1)
    print("Scoring QE_B: broken_src + gt...")
    out_B = model.predict(data_B, batch_size=4, gpus=1)
    print("Scoring QE_C: clean_src + mt_broken...")
    out_C = model.predict(data_C, batch_size=4, gpus=1)
    print("Scoring QE_D: clean_src + gt...")
    out_D = model.predict(data_D, batch_size=4, gpus=1)
    print("Scoring QE_random: random_src + mt_broken...")
    out_random = model.predict(data_random, batch_size=4, gpus=1)
    print("Scoring QE_empty: empty_src + mt_broken...")
    out_empty = model.predict(data_empty, batch_size=4, gpus=1)

    df["xcomet_A"] = out_A.scores
    df["xcomet_B"] = out_B.scores
    df["xcomet_C"] = out_C.scores
    df["xcomet_D"] = out_D.scores
    df["xcomet_random"] = out_random.scores
    df["xcomet_empty"] = out_empty.scores
    df.to_csv("scores/xcomet_smart_test.csv", index=False)

    A, B, C, D = out_A.scores, out_B.scores, out_C.scores, out_D.scores
    rand, empty = out_random.scores, out_empty.scores

    print(f"\n{'='*70}")
    print(f"xCOMET-XL (QE MODE) SMART vs DUMB TEST RESULTS")
    print(f"{'='*70}")

    print(f"\n--- Mean Scores ---")
    print(f"QE_A (broken_src + mt_broken):   {np.mean(A):.4f}")
    print(f"QE_B (broken_src + gt):          {np.mean(B):.4f}")
    print(f"QE_C (clean_src + mt_broken):    {np.mean(C):.4f}")
    print(f"QE_D (clean_src + gt):           {np.mean(D):.4f}")
    print(f"QE_random (random_src + mt):     {np.mean(rand):.4f}")
    print(f"QE_empty (empty_src + mt):       {np.mean(empty):.4f}")

    r_AC, _ = pearsonr(A, C)
    r_AB, _ = pearsonr(A, B)
    r_A_rand, _ = pearsonr(A, rand)
    r_A_empty, _ = pearsonr(A, empty)

    print(f"\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {r_AC:.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {r_AB:.4f}")
    print(f"QE_A vs QE_random (vs random src):     {r_A_rand:.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {r_A_empty:.4f}")

    score_drop_random = np.mean(A) - np.mean(rand)
    score_drop_empty = np.mean(A) - np.mean(empty)
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {score_drop_random:.4f}")
    print(f"Score drop with empty source:  {score_drop_empty:.4f}")
    if abs(score_drop_random) < 0.02 and abs(score_drop_empty) < 0.02:
        print(">> Model likely IGNORES source (Reason 1)")
    else:
        print(">> Model READS the source")

    mean_B = np.mean(B)
    mean_A = np.mean(A)
    print(f"\nQE_B (broken_src + gt) mean:       {mean_B:.4f}")
    print(f"QE_A (broken_src + mt_broken) mean: {mean_A:.4f}")
    if mean_B >= mean_A - 0.02:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    count_B_higher = sum(1 for a, b in zip(A, B) if b >= a)
    print(f"Sentences where gt scores >= mt_broken: {count_B_higher}/{len(df)}")

    # Also print error spans for first 3 sentences
    if hasattr(out_A, 'metadata') and hasattr(out_A.metadata, 'error_spans'):
        print(f"\n--- Error Spans (first 3 sentences) ---")
        for i in range(min(3, len(df))):
            print(f"\nRow {i+1}: {df['sent_written'].iloc[i][:60]}...")
            print(f"  Broken MT errors: {out_A.metadata.error_spans[i]}")
            print(f"  GT errors:        {out_B.metadata.error_spans[i]}")

    print(f"\nScores saved to scores/xcomet_smart_test.csv")

if __name__ == "__main__":
    main()
