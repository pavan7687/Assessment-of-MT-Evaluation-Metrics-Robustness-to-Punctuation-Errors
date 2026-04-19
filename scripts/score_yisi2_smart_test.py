"""
YiSi-2 (no-SRL variant) smart vs dumb test.

Following Lo (2019): word-level cross-lingual semantic similarity with IDF weighting.
We skip SRL since no production-grade Marathi SRL exists.

Uses XLM-RoBERTa-large token embeddings.
IDF computed from 9999 English-Marathi parallel sentences (Samanantar).

Algorithm per pair (src, mt):
  1. Tokenize src (English) and mt (Marathi) with XLM-R
  2. Get contextual token embeddings from layer 8 (mid-layer, best for lexical sem)
  3. Compute pairwise cosine similarity matrix between all mt and src tokens
  4. Precision: for each mt token, take max sim to any src token, weight by IDF_mr
     P = sum(max_sim_per_mt_token * idf_mr) / sum(idf_mr)
  5. Recall: for each src token, take max sim to any mt token, weight by IDF_en
     R = sum(max_sim_per_src_token * idf_en) / sum(idf_en)
  6. F-score = 2PR / (P+R)   -> final YiSi-2 score in [0, 1]
"""
import os
import math
import random
import pandas as pd
import numpy as np
import torch
from collections import Counter
from scipy.stats import pearsonr
from transformers import AutoTokenizer, AutoModel

ENCODER_NAME = "xlm-roberta-large"
LAYER = 8  # mid-layer, Lo (2019) and BERTScore both use mid-layers for lexical sim
BATCH = 8

# ---------- IDF ----------
def tokenize_for_idf(tokenizer, text):
    """Subword tokenization but keep only content tokens (strip special + whitespace markers)."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    toks = tokenizer.convert_ids_to_tokens(ids)
    return toks

def compute_idf(tokenizer, corpus_path):
    N = 0
    df_counts = Counter()
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            N += 1
            toks = set(tokenize_for_idf(tokenizer, line))
            for t in toks:
                df_counts[t] += 1
    idf = {t: math.log((N + 1) / (df + 1)) + 1.0 for t, df in df_counts.items()}
    return idf, N

# ---------- Embedding ----------
@torch.no_grad()
def encode_batch(tokenizer, model, sentences, device):
    """Return list of (token_ids, token_strs, embeddings [T, D]) per sentence, excluding special tokens."""
    enc = tokenizer(
        sentences, return_tensors="pt", padding=True, truncation=True, max_length=128
    ).to(device)
    out = model(**enc, output_hidden_states=True)
    hidden = out.hidden_states[LAYER]  # [B, T, D]

    results = []
    for i, sent in enumerate(sentences):
        ids = enc.input_ids[i]
        mask = enc.attention_mask[i]
        # drop pad and special tokens (CLS, SEP)
        keep = []
        for j, tid in enumerate(ids.tolist()):
            if mask[j].item() == 0:
                break
            if tid in tokenizer.all_special_ids:
                continue
            keep.append(j)
        if not keep:
            results.append(([], [], torch.zeros(0, hidden.size(-1))))
            continue
        keep_idx = torch.tensor(keep, device=device)
        toks = [tokenizer.convert_ids_to_tokens(ids[j].item()) for j in keep]
        emb = hidden[i][keep_idx]  # [K, D]
        # L2 normalize for cosine
        emb = torch.nn.functional.normalize(emb, dim=-1)
        results.append((keep, toks, emb.cpu()))
    return results

def encode_all(tokenizer, model, sentences, device):
    all_results = []
    for i in range(0, len(sentences), BATCH):
        batch = sentences[i:i+BATCH]
        # empty strings fail; replace with a single space
        batch = [s if s and s.strip() else " " for s in batch]
        all_results.extend(encode_batch(tokenizer, model, batch, device))
    return all_results

# ---------- YiSi-2 score for one pair ----------
def yisi2_pair(src_toks, src_emb, mt_toks, mt_emb, idf_src, idf_mt, fallback_idf=1.0):
    if len(src_toks) == 0 or len(mt_toks) == 0:
        return 0.0

    sim = src_emb @ mt_emb.T  # [|src|, |mt|]
    sim = sim.numpy()

    # Precision: for each mt token, max over src
    mt_max = sim.max(axis=0)  # [|mt|]
    w_mt = np.array([idf_mt.get(t, fallback_idf) for t in mt_toks])
    if w_mt.sum() == 0:
        P = 0.0
    else:
        P = float((mt_max * w_mt).sum() / w_mt.sum())

    # Recall: for each src token, max over mt
    src_max = sim.max(axis=1)  # [|src|]
    w_src = np.array([idf_src.get(t, fallback_idf) for t in src_toks])
    if w_src.sum() == 0:
        R = 0.0
    else:
        R = float((src_max * w_src).sum() / w_src.sum())

    if P + R == 0:
        return 0.0
    return 2 * P * R / (P + R)

# ---------- Main ----------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading XLM-RoBERTa-large...")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    model = AutoModel.from_pretrained(ENCODER_NAME).to(device)
    model.eval()

    print("Computing IDF from Samanantar corpus...")
    idf_en, N_en = compute_idf(tokenizer, "data/idf/en_corpus.txt")
    idf_mr, N_mr = compute_idf(tokenizer, "data/idf/mr_corpus.txt")
    print(f"  EN: {N_en} docs, {len(idf_en)} unique tokens")
    print(f"  MR: {N_mr} docs, {len(idf_mr)} unique tokens")
    fallback_en = math.log((N_en + 1) / (0 + 1)) + 1.0
    fallback_mr = math.log((N_mr + 1) / (0 + 1)) + 1.0

    df = pd.read_csv("translations/translations.csv")
    print(f"Loaded {len(df)} rows")

    random.seed(42)
    random_sources = df["sent_written"].tolist()
    random.shuffle(random_sources)
    for i in range(len(random_sources)):
        if random_sources[i] == df["sent_written"].iloc[i]:
            j = (i + 1) % len(random_sources)
            random_sources[i], random_sources[j] = random_sources[j], random_sources[i]

    # All unique source strings + translations to encode
    conditions = {
        "A": (df["sent_written"].tolist(), df["mt_broken"].tolist()),
        "B": (df["sent_written"].tolist(), df["gt"].tolist()),
        "C": (df["sent_meant"].tolist(),   df["mt_broken"].tolist()),
        "D": (df["sent_meant"].tolist(),   df["gt"].tolist()),
        "random": (random_sources,         df["mt_broken"].tolist()),
        "empty":  ([" "] * len(df),        df["mt_broken"].tolist()),
    }

    results = {}
    for name, (srcs, mts) in conditions.items():
        print(f"\nEncoding + scoring condition {name}...")
        src_enc = encode_all(tokenizer, model, srcs, device)
        mt_enc  = encode_all(tokenizer, model, mts,  device)
        scores = []
        for (_, s_toks, s_emb), (_, m_toks, m_emb) in zip(src_enc, mt_enc):
            sc = yisi2_pair(s_toks, s_emb, m_toks, m_emb,
                            idf_en, idf_mr,
                            fallback_idf=(fallback_en + fallback_mr) / 2)
            scores.append(sc)
        results[name] = np.array(scores)
        print(f"  mean={results[name].mean():.4f}")

    A, B, C, D = results["A"], results["B"], results["C"], results["D"]
    R, E = results["random"], results["empty"]

    df["yisi2_A"] = A; df["yisi2_B"] = B; df["yisi2_C"] = C
    df["yisi2_D"] = D; df["yisi2_random"] = R; df["yisi2_empty"] = E
    df.to_csv("scores/yisi2_smart_test.csv", index=False)

    print(f"\n{'='*70}")
    print("YiSi-2 (no-SRL, XLM-R-large, IDF=Samanantar-10k) SMART vs DUMB")
    print(f"{'='*70}")
    print(f"\n--- Mean Scores (0-1) ---")
    print(f"QE_A (broken_src + mt_broken):   {A.mean():.4f}")
    print(f"QE_B (broken_src + gt):          {B.mean():.4f}")
    print(f"QE_C (clean_src + mt_broken):    {C.mean():.4f}")
    print(f"QE_D (clean_src + gt):           {D.mean():.4f}")
    print(f"QE_random (random_src + mt):     {R.mean():.4f}")
    print(f"QE_empty (empty_src + mt):       {E.mean():.4f}")

    def safe_r(x, y):
        if np.std(x) == 0 or np.std(y) == 0: return float("nan")
        return pearsonr(x, y)[0]

    print(f"\n--- Pearson Correlations with QE_A ---")
    print(f"QE_A vs QE_C (broken vs clean src):    {safe_r(A, C):.4f}")
    print(f"QE_A vs QE_B (mt_broken vs gt):        {safe_r(A, B):.4f}")
    print(f"QE_A vs QE_random (vs random src):     {safe_r(A, R):.4f}")
    print(f"QE_A vs QE_empty (vs empty src):       {safe_r(A, E):.4f}")

    drop_rnd = A.mean() - R.mean()
    drop_emp = A.mean() - E.mean()
    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_rnd:.4f}")
    print(f"Score drop with empty source:  {drop_emp:.4f}")
    if abs(drop_rnd) < 0.02 and abs(drop_emp) < 0.02:
        print(">> Model likely IGNORES source")
    else:
        print(">> Model READS the source")

    print(f"\nQE_B mean: {B.mean():.4f}   QE_A mean: {A.mean():.4f}")
    if B.mean() >= A.mean() - 0.02:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching only)")

    gt_higher = int(np.sum(B >= A))
    print(f"Sentences where gt >= mt_broken: {gt_higher}/{len(df)}")

    print(f"\nSaved to scores/yisi2_smart_test.csv")

if __name__ == "__main__":
    main()
