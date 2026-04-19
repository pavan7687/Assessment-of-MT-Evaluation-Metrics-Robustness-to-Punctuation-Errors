"""
Convert IndicMT-Eval JSONL data to COMET training CSV format.
Uses all 5 languages (Hi, Mr, Gu, Ta, Ml) like the original paper.
"""
import json
import pandas as pd
import os

data_dir = "/tmp/indicmt_eval/Dataset/Indic MT Eval"
output_dir = "data"

all_train = []
all_val = []
all_test = []
skipped = 0

for lang in ["Hin", "Mar", "Guj", "Tam", "Mal"]:
    for split, container in [("train", all_train), ("val", all_val), ("test", all_test)]:
        filepath = os.path.join(data_dir, f"{lang}_{split}.jsonl")
        with open(filepath, "r") as f:
            for line in f:
                item = json.loads(line)
                score_str = item.get("da_norm_score", "").strip()
                if score_str == "":
                    skipped += 1
                    continue
                container.append({
                    "src": item["src"],
                    "mt": item["translation"],
                    "ref": item["ref"],
                    "score": float(score_str)
                })

train_df = pd.DataFrame(all_train)
val_df = pd.DataFrame(all_val)
test_df = pd.DataFrame(all_test)

train_df.to_csv(f"{output_dir}/indic_comet_train.csv", index=False)
val_df.to_csv(f"{output_dir}/indic_comet_val.csv", index=False)
test_df.to_csv(f"{output_dir}/indic_comet_test.csv", index=False)

print(f"Train: {len(train_df)} rows")
print(f"Val:   {len(val_df)} rows")
print(f"Test:  {len(test_df)} rows")
print(f"Skipped (empty score): {skipped}")
print(f"\nSample train row:")
print(train_df.iloc[0])
