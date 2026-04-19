"""
Score MT outputs using trained Indic-COMET model.
Compare broken source translations vs clean source translations.
"""
import sys
sys.path.insert(0, "/tmp/indicmt_eval/COMET")

from comet import load_from_checkpoint
import pandas as pd

def main():
    ckpt_path = "data/indic_comet_ckpt/checkpoints/indic-comet-epoch=5-val_kendall=0.470.ckpt"
    
    print("Loading Indic-COMET model...")
    model = load_from_checkpoint(ckpt_path)
    print("Model loaded")

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    # Prepare data for broken source MT
    broken_data = [
        {"src": row["sent_written"], "mt": row["mt_broken"], "ref": row["gt"]}
        for _, row in df.iterrows()
    ]

    # Prepare data for clean source MT
    clean_data = [
        {"src": row["sent_meant"], "mt": row["mt_clean"], "ref": row["gt"]}
        for _, row in df.iterrows()
    ]

    print("\nScoring broken source translations...")
    broken_output = model.predict(broken_data, batch_size=8, gpus=1)

    print("\nScoring clean source translations...")
    clean_output = model.predict(clean_data, batch_size=8, gpus=1)

    # Save scores
    df["indic_comet_broken"] = broken_output.scores
    df["indic_comet_clean"] = clean_output.scores
    df["score_diff"] = df["indic_comet_clean"] - df["indic_comet_broken"]

    df.to_csv("scores/indic_comet_scores.csv", index=False)

    # Print results
    print("\n" + "="*60)
    print("INDIC-COMET ROBUSTNESS RESULTS")
    print("="*60)
    print(f"Broken source MT  - Mean score: {df['indic_comet_broken'].mean():.4f}")
    print(f"Clean source MT   - Mean score: {df['indic_comet_clean'].mean():.4f}")
    print(f"Score difference  - Mean:       {df['score_diff'].mean():.4f}")
    print(f"Score difference  - Std:        {df['score_diff'].std():.4f}")
    print(f"\nSystem-level scores:")
    print(f"  Broken source: {broken_output.system_score:.4f}")
    print(f"  Clean source:  {clean_output.system_score:.4f}")
    print(f"\nRows where broken > clean: {(df['score_diff'] < 0).sum()}/{len(df)}")
    print(f"Rows where clean > broken: {(df['score_diff'] > 0).sum()}/{len(df)}")
    print(f"\nPer punct_type analysis:")
    grouped = df.groupby("punct_type").agg(
        broken_mean=("indic_comet_broken", "mean"),
        clean_mean=("indic_comet_clean", "mean"),
        diff_mean=("score_diff", "mean"),
        count=("score_diff", "count")
    ).round(4)
    print(grouped.to_string())
    print("\nScores saved to scores/indic_comet_scores.csv")

if __name__ == "__main__":
    main()
