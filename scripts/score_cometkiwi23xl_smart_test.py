"""
Smart vs Dumb test for CometKiwi-23-XL.
"""
from comet import download_model, load_from_checkpoint
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import random

def main():
    print("Loading CometKiwi-23-XL...")
    model_path = download_model("Unbabel/wmt23-cometkiwi-da-xl")
    model = load_from_checkpoint(model_path)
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

    data_A = [{"src": r["sent_written"], "mt": r["mt_broken"]} for _, r in df.iterrows()]
    data_B = [{"src": r["sent_written"], "mt": r["gt"]}        for _, r in df.iterrows()]
    data_C = [{"src": r["sent_meant"],   "mt": r["mt_broken"]} for _, r in df.iterrows()]
    data_D = [{"src": r["sent_meant"],   "mt": r["gt"]}        for _, r in df.iterrows()]
    data_R = [{"src": random_sources[i], "mt": r["mt_broken"]} for i, (_, r) in enumerate(df.iterrows())]
    data_E = [{"src": "empty", "mt": r["mt_broken"]}           for _, r in df.iterrows()]

    print("\nQE_A: broken_src + mt_broken"); out_A = model.predict(data_A, batch_size=4, gpus=1)
    print("QE_B: broken_src + gt");          out_B = model.predict(data_B, batch_size=4, gpus=1)
    print("QE_C: clean_src + mt_broken");    out_C = model.predict(data_C, batch_size=4, gpus=1)
    print("QE_D: clean_src + gt");           out_D = model.predict(data_D, batch_size=4, gpus=1)
    print("QE_random");                      out_R = model.predict(data_R, batch_size=4, gpus=1)
    print("QE_empty");                       out_E = model.predict(data_E, batch_size=4, gpus=1)

    df["ckiwi23xl_A"] = out_A.scores
    df["ckiwi23xl_B"] = out_B.scores
    df["ckiwi23xl_C"] = out_C.scores
    df["ckiwi23xl_D"] = out_D.scores
    df["ckiwi23xl_random"] = out_R.scores
    df["ckiwi23xl_empty"]  = out_E.scores
    df.to_csv("scores/cometkiwi23xl_smart_test.csv", index=False)

    A, B, C, D = out_A.scores, out_B.scores, out_C.scores, out_D.scores
    R, E = out_R.scores, out_E.scores

    print(f"\n{'='*70}")
    print("CometKiwi-23-XL SMART vs DUMB TEST RESULTS")
    print(f"{'='*70}")
    print(f"\n--- Mean Scores ---")
    print(f"QE_A (broken_src + mt_broken):   {np.mean(A):.4f}")
    print(f"QE_B (broken_src + gt):          {np.mean(B):.4f}")
    print(f"QE_C (clean_src + mt_broken):    {np.mean(C):.4f}")
    print(f"QE_D (clean_src + gt):           {np.mean(D):.4f}")
    print(f"QE_random (random_src + mt):     {np.mean(R):.4f}")
    print(f"QE_empty (empty_src + mt):       {np.mean(E):.4f}")

    r_AC, _    = pearsonr(A, C)
    r_AB, _    = pearsonr(A, B)
    r_A_rnd, _ = pearsonr(A, R)
    r_A_emp, _ = pearsonr(A, E)
    print(f"\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {r_AC:.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {r_AB:.4f}")
    print(f"QE_A vs QE_random (vs random src):     {r_A_rnd:.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {r_A_emp:.4f}")

    drop_rnd = np.mean(A) - np.mean(R)
    drop_emp = np.mean(A) - np.mean(E)
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_rnd:.4f}")
    print(f"Score drop with empty source:  {drop_emp:.4f}")
    if abs(drop_rnd) < 0.02 and abs(drop_emp) < 0.02:
        print(">> Model likely IGNORES source")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B (broken_src + gt) mean:       {np.mean(B):.4f}")
    print(f"QE_A (broken_src + mt_broken) mean: {np.mean(A):.4f}")
    if np.mean(B) >= np.mean(A) - 0.02:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB")

    gt_higher = sum(1 for a, b in zip(A, B) if b >= a)
    print(f"Sentences where gt scores >= mt_broken: {gt_higher}/{len(df)}")
    print(f"\nScores saved to scores/cometkiwi23xl_smart_test.csv")

if __name__ == "__main__":
    main()
