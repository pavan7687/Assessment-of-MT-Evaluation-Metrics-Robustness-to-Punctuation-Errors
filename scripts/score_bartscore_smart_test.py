"""
Smart vs Dumb test for BARTScore using mBART-50.
Score = mean log P(mt | src), teacher-forced.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import torch
import random
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast

MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"
SRC_LANG   = "en_XX"
TGT_LANG   = "mr_IN"

def score_pairs(model, tokenizer, device, pairs, batch_size=4):
    scores = []
    model.eval()
    tokenizer.src_lang = SRC_LANG
    tokenizer.tgt_lang = TGT_LANG

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i+batch_size]
        srcs = [p[0] if p[0] else " " for p in batch]
        mts  = [p[1] if p[1] else " " for p in batch]

        enc = tokenizer(
            srcs,
            text_target=mts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        labels = enc.labels.clone()
        labels[labels == tokenizer.pad_token_id] = -100

        with torch.no_grad():
            out = model(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                labels=labels,
            )
            logits = out.logits
            logprobs = torch.log_softmax(logits, dim=-1)
            gathered = logprobs.gather(2, enc.labels.unsqueeze(-1)).squeeze(-1)
            mask = (labels != -100).float()
            tok_logp = (gathered * mask).sum(dim=1)
            tok_cnt  = mask.sum(dim=1).clamp(min=1)
            mean_logp = (tok_logp / tok_cnt).cpu().numpy()
            scores.extend(mean_logp.tolist())
        print(f"  {min(i+batch_size, len(pairs))}/{len(pairs)}")
    return np.array(scores)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading mBART-50...")
    tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_NAME)
    model = MBartForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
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

    pairs_A = list(zip(df["sent_written"].tolist(), df["mt_broken"].tolist()))
    pairs_B = list(zip(df["sent_written"].tolist(), df["gt"].tolist()))
    pairs_C = list(zip(df["sent_meant"].tolist(),   df["mt_broken"].tolist()))
    pairs_D = list(zip(df["sent_meant"].tolist(),   df["gt"].tolist()))
    pairs_R = list(zip(random_sources,              df["mt_broken"].tolist()))
    pairs_E = list(zip([""] * len(df),              df["mt_broken"].tolist()))

    print("\nQE_A: broken_src + mt_broken"); A = score_pairs(model, tokenizer, device, pairs_A)
    print("QE_B: broken_src + gt");          B = score_pairs(model, tokenizer, device, pairs_B)
    print("QE_C: clean_src + mt_broken");    C = score_pairs(model, tokenizer, device, pairs_C)
    print("QE_D: clean_src + gt");           D = score_pairs(model, tokenizer, device, pairs_D)
    print("QE_random");                      R = score_pairs(model, tokenizer, device, pairs_R)
    print("QE_empty");                       E = score_pairs(model, tokenizer, device, pairs_E)

    df["bart_A"]=A; df["bart_B"]=B; df["bart_C"]=C
    df["bart_D"]=D; df["bart_random"]=R; df["bart_empty"]=E
    df.to_csv("scores/bartscore_smart_test.csv", index=False)

    print(f"\n{'='*70}")
    print("BARTScore (mBART-50) SMART vs DUMB TEST RESULTS")
    print(f"{'='*70}")
    print("Note: BARTScore outputs log-probabilities (negative). Higher (less negative) = better.")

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
    print(f"Score drop with random source: {drop_rnd:.4f} (positive = random is worse)")
    print(f"Score drop with empty source:  {drop_emp:.4f}")
    if abs(drop_rnd) < 0.05 and abs(drop_emp) < 0.05:
        print(">> Model likely IGNORES source")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B (broken_src + gt) mean:       {np.mean(B):.4f}")
    print(f"QE_A (broken_src + mt_broken) mean: {np.mean(A):.4f}")
    if np.mean(B) >= np.mean(A) - 0.05:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    gt_higher = sum(1 for a, b in zip(A, B) if b >= a)
    print(f"Sentences where gt logprob >= mt_broken: {gt_higher}/{len(df)}")

    print(f"\nScores saved to scores/bartscore_smart_test.csv")

if __name__ == "__main__":
    main()
