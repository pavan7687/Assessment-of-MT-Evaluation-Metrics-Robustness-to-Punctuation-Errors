"""
Smart vs Dumb test for CometKiwi.
Tests if the model recovers user intent from broken source.
"""

from comet import download_model, load_from_checkpoint
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import random

def main():
    print("Loading CometKiwi model...")
    model_path = download_model("Unbabel/wmt22-cometkiwi-da")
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

    data_A = [{"src": row["sent_written"], "mt": row["mt_broken"]} for _, row in df.iterrows()]
    data_B = [{"src": row["sent_written"], "mt": row["gt"]} for _, row in df.iterrows()]
    data_C = [{"src": row["sent_meant"], "mt": row["mt_broken"]} for _, row in df.iterrows()]
    data_D = [{"src": row["sent_meant"], "mt": row["gt"]} for _, row in df.iterrows()]
    data_random = [{"src": random_sources[i], "mt": row["mt_broken"]} for i, (_, row) in enumerate(df.iterrows())]
    data_empty = [{"src": "", "mt": row["mt_broken"]} for _, row in df.iterrows()]

    print("\nScoring QE_A: broken_src + mt_broken...")
    out_A = model.predict(data_A, batch_size=8, gpus=1)
    print("Scoring QE_B: broken_src + gt...")
    out_B = model.predict(data_B, batch_size=8, gpus=1)
    print("Scoring QE_C: clean_src + mt_broken...")
    out_C = model.predict(data_C, batch_size=8, gpus=1)
    print("Scoring QE_D: clean_src + gt...")
    out_D = model.predict(data_D, batch_size=8, gpus=1)
    print("Scoring QE_random: random_src + mt_broken...")
    out_random = model.predict(data_random, batch_size=8, gpus=1)
    print("Scoring QE_empty: empty_src + mt_broken...")
    out_empty = model.predict(data_empty, batch_size=8, gpus=1)

    df["QE_A_broken_src_broken_mt"] = out_A.scores
    df["QE_B_broken_src_gt"] = out_B.scores
    df["QE_C_clean_src_broken_mt"] = out_C.scores
    df["QE_D_clean_src_gt"] = out_D.scores
    df["QE_random_src_broken_mt"] = out_random.scores
    df["QE_empty_src_broken_mt"] = out_empty.scores
    df.to_csv("scores/cometkiwi_smart_test.csv", index=False)

    print("\n" + "="*70)
    print("COMETKIWI SMART vs DUMB TEST RESULTS")
    print("="*70)
    print(f"\n--- Mean Scores ---")
    print(f"QE_A (broken_src + mt_broken):   {np.mean(out_A.scores):.4f}")
    print(f"QE_B (broken_src + gt):          {np.mean(out_B.scores):.4f}")
    print(f"QE_C (clean_src + mt_broken):    {np.mean(out_C.scores):.4f}")
    print(f"QE_D (clean_src + gt):           {np.mean(out_D.scores):.4f}")
    print(f"QE_random (random_src + mt):     {np.mean(out_random.scores):.4f}")
    print(f"QE_empty (empty_src + mt):       {np.mean(out_empty.scores):.4f}")

    r_AC, _ = pearsonr(out_A.scores, out_C.scores)
    r_AB, _ = pearsonr(out_A.scores, out_B.scores)
    r_A_rand, _ = pearsonr(out_A.scores, out_random.scores)
    r_A_empty, _ = pearsonr(out_A.scores, out_empty.scores)

    print(f"\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {r_AC:.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {r_AB:.4f}")
    print(f"QE_A vs QE_random (vs random src):     {r_A_rand:.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {r_A_empty:.4f}")

    print(f"\n--- Smart vs Dumb Analysis ---")
    score_drop_random = np.mean(out_A.scores) - np.mean(out_random.scores)
    score_drop_empty = np.mean(out_A.scores) - np.mean(out_empty.scores)
    print(f"Score drop with random source: {score_drop_random:.4f}")
    print(f"Score drop with empty source:  {score_drop_empty:.4f}")
    if abs(score_drop_random) < 0.02 and abs(score_drop_empty) < 0.02:
        print(">> Model likely IGNORES source (Reason 1)")
    else:
        print(">> Model READS the source")

    mean_B = np.mean(out_B.scores)
    mean_A = np.mean(out_A.scores)
    print(f"\nQE_B (broken_src + gt) mean:       {mean_B:.4f}")
    print(f"QE_A (broken_src + mt_broken) mean: {mean_A:.4f}")
    if mean_B >= mean_A - 0.02:
        print(">> Model values intended meaning translation equally or more")
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Model prefers literal translation over intended meaning")
        print(">> Evidence for DUMB (surface matching only)")

    count_B_higher = sum(1 for a, b in zip(out_A.scores, out_B.scores) if b >= a)
    print(f"\nSentences where gt scores >= mt_broken: {count_B_higher}/{len(df)}")
    print(f"\nScores saved to scores/cometkiwi_smart_test.csv")

if __name__ == "__main__":
    main()
