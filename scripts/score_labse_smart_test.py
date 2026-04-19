"""
Smart vs Dumb test for LaBSE (cosine similarity based QE).
Score = cosine(embed(src), embed(mt))
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import random

def score_pairs(model, pairs):
    srcs = [p[0] for p in pairs]
    mts  = [p[1] for p in pairs]
    src_emb = model.encode(srcs, convert_to_numpy=True, show_progress_bar=False)
    mt_emb  = model.encode(mts,  convert_to_numpy=True, show_progress_bar=False)
    # row-wise cosine similarity
    scores = np.array([
        cosine_similarity(src_emb[i].reshape(1, -1), mt_emb[i].reshape(1, -1))[0][0]
        for i in range(len(pairs))
    ])
    return scores

def main():
    print("Loading LaBSE...")
    model = SentenceTransformer("sentence-transformers/LaBSE")
    print("Model loaded")

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    random_sources = df["sent_written"].tolist()
    random.shuffle(random_sources)
    for i in range(len(random_sources)):
        if random_sources[i] == df["sent_written"].iloc[i]:
            j = (i + 1) % len(random_sources)
            random_sources[i], random_sources[j] = random_sources[j], random_sources[i]

    pairs_A      = list(zip(df["sent_written"].tolist(), df["mt_broken"].tolist()))
    pairs_B      = list(zip(df["sent_written"].tolist(), df["gt"].tolist()))
    pairs_C      = list(zip(df["sent_meant"].tolist(),   df["mt_broken"].tolist()))
    pairs_D      = list(zip(df["sent_meant"].tolist(),   df["gt"].tolist()))
    pairs_random = list(zip(random_sources,              df["mt_broken"].tolist()))
    pairs_empty  = list(zip([""] * len(df),              df["mt_broken"].tolist()))

    print("\nScoring QE_A: broken_src + mt_broken...")
    A = score_pairs(model, pairs_A)
    print("Scoring QE_B: broken_src + gt...")
    B = score_pairs(model, pairs_B)
    print("Scoring QE_C: clean_src + mt_broken...")
    C = score_pairs(model, pairs_C)
    print("Scoring QE_D: clean_src + gt...")
    D = score_pairs(model, pairs_D)
    print("Scoring QE_random: random_src + mt_broken...")
    R = score_pairs(model, pairs_random)
    print("Scoring QE_empty: empty_src + mt_broken...")
    E = score_pairs(model, pairs_empty)

    df["labse_A"] = A
    df["labse_B"] = B
    df["labse_C"] = C
    df["labse_D"] = D
    df["labse_random"] = R
    df["labse_empty"]  = E
    df.to_csv("scores/labse_smart_test.csv", index=False)

    print(f"\n{'='*70}")
    print("LaBSE SMART vs DUMB TEST RESULTS")
    print(f"{'='*70}")

    print(f"\n--- Mean Scores ---")
    print(f"QE_A (broken_src + mt_broken):   {np.mean(A):.4f}")
    print(f"QE_B (broken_src + gt):          {np.mean(B):.4f}")
    print(f"QE_C (clean_src + mt_broken):    {np.mean(C):.4f}")
    print(f"QE_D (clean_src + gt):           {np.mean(D):.4f}")
    print(f"QE_random (random_src + mt):     {np.mean(R):.4f}")
    print(f"QE_empty (empty_src + mt):       {np.mean(E):.4f}")

    r_AC, _     = pearsonr(A, C)
    r_AB, _     = pearsonr(A, B)
    r_A_rand, _ = pearsonr(A, R)
    r_A_empt, _ = pearsonr(A, E)

    print(f"\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {r_AC:.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {r_AB:.4f}")
    print(f"QE_A vs QE_random (vs random src):     {r_A_rand:.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {r_A_empt:.4f}")

    drop_rand = np.mean(A) - np.mean(R)
    drop_emp  = np.mean(A) - np.mean(E)
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_rand:.4f}")
    print(f"Score drop with empty source:  {drop_emp:.4f}")
    if abs(drop_rand) < 0.02 and abs(drop_emp) < 0.02:
        print(">> Model likely IGNORES source (Reason 1)")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B (broken_src + gt) mean:       {np.mean(B):.4f}")
    print(f"QE_A (broken_src + mt_broken) mean: {np.mean(A):.4f}")
    if np.mean(B) >= np.mean(A) - 0.02:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    count_B_higher = sum(1 for a, b in zip(A, B) if b >= a)
    print(f"Sentences where gt scores >= mt_broken: {count_B_higher}/{len(df)}")

    print(f"\nScores saved to scores/labse_smart_test.csv")

if __name__ == "__main__":
    main()
