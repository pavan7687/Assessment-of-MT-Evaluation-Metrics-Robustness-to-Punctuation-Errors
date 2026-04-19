"""
Smart vs Dumb test for MonoTransQuest and SiameseTransQuest.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import random

def predict_siamese(model, pairs):
    scores = []
    for pair in pairs:
        score = model.predict([pair])
        scores.append(float(score))
    return scores

def main():
    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    random_sources = df["sent_written"].tolist()
    random.shuffle(random_sources)
    for i in range(len(random_sources)):
        if random_sources[i] == df["sent_written"].iloc[i]:
            swap_idx = (i + 1) % len(random_sources)
            random_sources[i], random_sources[swap_idx] = random_sources[swap_idx], random_sources[i]

    pairs_A = [[s, m] for s, m in zip(df["sent_written"].tolist(), df["mt_broken"].tolist())]
    pairs_B = [[s, m] for s, m in zip(df["sent_written"].tolist(), df["gt"].tolist())]
    pairs_C = [[s, m] for s, m in zip(df["sent_meant"].tolist(), df["mt_broken"].tolist())]
    pairs_D = [[s, m] for s, m in zip(df["sent_meant"].tolist(), df["gt"].tolist())]
    pairs_random = [[s, m] for s, m in zip(random_sources, df["mt_broken"].tolist())]
    pairs_empty = [["empty", m] for m in df["mt_broken"].tolist()]

    # ===== MonoTransQuest =====
    print("\n" + "="*70)
    print("MONOTRANSQUEST")
    print("="*70)
    from transquest.algo.sentence_level.monotransquest.run_model import MonoTransQuestModel
    mono_model = MonoTransQuestModel('xlmroberta', 'TransQuest/monotransquest-da-multilingual', use_cuda=True)

    print("Scoring QE_A: broken_src + mt_broken...")
    mono_A, _ = mono_model.predict(pairs_A)
    print("Scoring QE_B: broken_src + gt...")
    mono_B, _ = mono_model.predict(pairs_B)
    print("Scoring QE_C: clean_src + mt_broken...")
    mono_C, _ = mono_model.predict(pairs_C)
    print("Scoring QE_D: clean_src + gt...")
    mono_D, _ = mono_model.predict(pairs_D)
    print("Scoring QE_random: random_src + mt_broken...")
    mono_random, _ = mono_model.predict(pairs_random)
    print("Scoring QE_empty: empty_src + mt_broken...")
    mono_empty, _ = mono_model.predict(pairs_empty)

    del mono_model
    import torch
    torch.cuda.empty_cache()

    # ===== SiameseTransQuest =====
    print("\n" + "="*70)
    print("SIAMESETRANSQUEST")
    print("="*70)
    from transquest.algo.sentence_level.siamesetransquest.run_model import SiameseTransQuestModel
    siam_model = SiameseTransQuestModel('TransQuest/siamesetransquest-da-multilingual')

    print("Scoring QE_A: broken_src + mt_broken...")
    siam_A = predict_siamese(siam_model, pairs_A)
    print("Scoring QE_B: broken_src + gt...")
    siam_B = predict_siamese(siam_model, pairs_B)
    print("Scoring QE_C: clean_src + mt_broken...")
    siam_C = predict_siamese(siam_model, pairs_C)
    print("Scoring QE_D: clean_src + gt...")
    siam_D = predict_siamese(siam_model, pairs_D)
    print("Scoring QE_random: random_src + mt_broken...")
    siam_random = predict_siamese(siam_model, pairs_random)
    print("Scoring QE_empty: empty_src + mt_broken...")
    siam_empty = predict_siamese(siam_model, pairs_empty)

    # Save all scores
    df["mono_A"] = mono_A
    df["mono_B"] = mono_B
    df["mono_C"] = mono_C
    df["mono_D"] = mono_D
    df["mono_random"] = mono_random
    df["mono_empty"] = mono_empty
    df["siam_A"] = siam_A
    df["siam_B"] = siam_B
    df["siam_C"] = siam_C
    df["siam_D"] = siam_D
    df["siam_random"] = siam_random
    df["siam_empty"] = siam_empty
    df.to_csv("scores/transquest_smart_test.csv", index=False)

    for name, A, B, C, D, rand, empty in [
        ("MonoTransQuest", mono_A, mono_B, mono_C, mono_D, mono_random, mono_empty),
        ("SiameseTransQuest", siam_A, siam_B, siam_C, siam_D, siam_random, siam_empty)
    ]:
        print(f"\n{'='*70}")
        print(f"{name} SMART vs DUMB TEST RESULTS")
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

    print(f"\nScores saved to scores/transquest_smart_test.csv")

if __name__ == "__main__":
    main()
