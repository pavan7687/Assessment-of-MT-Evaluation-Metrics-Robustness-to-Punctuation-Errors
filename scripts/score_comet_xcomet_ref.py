"""
Reference-based COMET family:
  1. COMET (Unbabel/wmt22-comet-da) — original reference-based COMET
  2. xCOMET-XL — same model as your QE run, but now with reference

For each: score (gt, mt_broken) and (gt, mt_clean).
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from comet import download_model, load_from_checkpoint

def report(name, broken, clean, df):
    print(f"\n{'='*70}")
    print(f"{name}  (reference-based)")
    print(f"{'='*70}")
    print(f"\n--- Mean Scores ---")
    print(f"mt_broken vs gt:  {np.mean(broken):.4f}")
    print(f"mt_clean  vs gt:  {np.mean(clean):.4f}")
    drop = np.mean(clean) - np.mean(broken)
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
        b_arr = np.array(broken); c_arr = np.array(clean)
        for ptype in sorted(df["punct_type"].unique()):
            mask = (df["punct_type"] == ptype).values
            n = int(mask.sum())
            if n == 0: continue
            rows.append((ptype, n, b_arr[mask].mean(), c_arr[mask].mean(),
                         c_arr[mask].mean() - b_arr[mask].mean()))
        ptable = pd.DataFrame(rows,
            columns=["punct_type", "n", "broken_mean", "clean_mean", "drop"]
        ).round(4)
        print(ptable.to_string(index=False))

def make_data(df, hyp_col):
    return [
        {"src": r["sent_written"] if hyp_col == "mt_broken" else r["sent_meant"],
         "mt":  r[hyp_col],
         "ref": r["gt"]}
        for _, r in df.iterrows()
    ]

def main():
    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")
    out_df = df.copy()

    # Build inputs (note: src is the matching one for each MT - broken_src+mt_broken, clean_src+mt_clean)
    data_broken = [
        {"src": r["sent_written"], "mt": r["mt_broken"], "ref": r["gt"]}
        for _, r in df.iterrows()
    ]
    data_clean = [
        {"src": r["sent_meant"], "mt": r["mt_clean"], "ref": r["gt"]}
        for _, r in df.iterrows()
    ]

    # ===== 1. COMET (wmt22-comet-da) =====
    print("\nLoading COMET (Unbabel/wmt22-comet-da)...")
    p = download_model("Unbabel/wmt22-comet-da")
    comet = load_from_checkpoint(p)

    print("Scoring broken...")
    out_b = comet.predict(data_broken, batch_size=8, gpus=1)
    print("Scoring clean...")
    out_c = comet.predict(data_clean, batch_size=8, gpus=1)

    out_df["comet_broken"] = out_b.scores
    out_df["comet_clean"]  = out_c.scores
    out_df.to_csv("scores/refbased_comet.csv", index=False)
    report("COMET (wmt22-comet-da)", out_b.scores, out_c.scores, df)

    del comet
    import torch
    torch.cuda.empty_cache()

    # ===== 2. xCOMET-XL (reference-based mode) =====
    print("\nLoading xCOMET-XL...")
    p = download_model("Unbabel/XCOMET-XL")
    xcomet = load_from_checkpoint(p)

    print("Scoring broken...")
    out_b2 = xcomet.predict(data_broken, batch_size=4, gpus=1)
    print("Scoring clean...")
    out_c2 = xcomet.predict(data_clean, batch_size=4, gpus=1)

    out_df["xcomet_ref_broken"] = out_b2.scores
    out_df["xcomet_ref_clean"]  = out_c2.scores
    out_df.to_csv("scores/refbased_comet.csv", index=False)
    report("xCOMET-XL (reference-based mode)", out_b2.scores, out_c2.scores, df)

    # corpus-level summary
    print(f"\n{'='*70}")
    print("CORPUS-LEVEL SUMMARY (ref-based COMET family)")
    print(f"{'='*70}")
    summary = [
        ("COMET-DA",       np.mean(out_b.scores),  np.mean(out_c.scores),
                           np.mean(out_c.scores) - np.mean(out_b.scores)),
        ("xCOMET-XL-ref",  np.mean(out_b2.scores), np.mean(out_c2.scores),
                           np.mean(out_c2.scores) - np.mean(out_b2.scores)),
    ]
    s_df = pd.DataFrame(summary, columns=["metric", "broken", "clean", "drop"]).round(4)
    print(s_df.to_string(index=False))
    print("\nSaved to scores/refbased_comet.csv")

if __name__ == "__main__":
    main()
