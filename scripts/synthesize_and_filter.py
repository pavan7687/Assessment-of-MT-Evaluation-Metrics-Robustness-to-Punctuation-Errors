"""
Generate (clean, broken) source pairs, translate both through M2M100,
and filter using LaBSE cosine to keep only pairs where MT output actually differs.
Reports threshold distributions (< 0.98, 0.95, 0.90, 0.85) for later analysis.
"""
import random
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

random.seed(42)

# ---------- Punctuation mutations ----------
def remove_random_comma(s):
    if ',' not in s: return None
    positions = [i for i, c in enumerate(s) if c == ',']
    i = random.choice(positions)
    return s[:i] + s[i+1:]

def remove_apostrophe(s):    return s.replace("'", "", 1) if "'" in s else None
def remove_semicolon(s):     return s.replace(';', '', 1) if ';' in s else None
def remove_colon(s):         return s.replace(':', '', 1) if ':' in s else None
def remove_quotes(s):        return s.replace('"', '') if '"' in s else None
def remove_parenthesis(s):   return s.replace('(', '').replace(')', '') if '(' in s or ')' in s else None
def remove_hyphen(s):        return s.replace('-', '', 1) if '-' in s else None
def remove_question_mark(s): return s.replace('?', '', 1) if '?' in s else None
def remove_slash(s):         return s.replace('/', '', 1) if '/' in s else None

MUTATIONS = [
    ("Comma",         remove_random_comma),
    ("Apostrophe",    remove_apostrophe),
    ("Semi Colon",    remove_semicolon),
    ("Colon",         remove_colon),
    ("Quotes",        remove_quotes),
    ("Parenthesis",   remove_parenthesis),
    ("Hyphen",        remove_hyphen),
    ("Question Mark", remove_question_mark),
    ("Slash",         remove_slash),
]

PER_TYPE = 20000        # up from 300
THRESHOLD = 0.98        # main keep/drop threshold
MT_BATCH = 16
LABSE_BATCH = 32

# ---------- MT + LaBSE ----------
def load_mt(device):
    print("Loading M2M100...")
    mt_path = "data/m2m100_418M"
    tok = M2M100Tokenizer.from_pretrained(mt_path, src_lang="en")
    model = M2M100ForConditionalGeneration.from_pretrained(mt_path).to(device).eval()
    return tok, model

def translate_batch(tok, model, sentences, device, batch_size=MT_BATCH):
    out = []
    total = len(sentences)
    for i in range(0, total, batch_size):
        batch = sentences[i:i+batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=tok.get_lang_id("mr"),
                max_length=256,
            )
        out.extend(tok.batch_decode(generated, skip_special_tokens=True))
        if (i // batch_size) % 50 == 0:
            print(f"  translated {min(i+batch_size, total)}/{total}")
    return out

# ---------- Main ----------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load clean English sentences
    with open("data/idf/en_corpus.txt", encoding="utf-8") as f:
        clean_sents = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(clean_sents)} clean English sentences")

    # Collect raw candidates
    candidates = []
    for ptype, fn in MUTATIONS:
        matches = [s for s in clean_sents if fn(s) is not None]
        print(f"  {ptype}: {len(matches)} candidates available (will sample up to {PER_TYPE})")
        random.shuffle(matches)
        for clean_src in matches[:PER_TYPE]:
            broken_src = fn(clean_src)
            if broken_src is None or broken_src == clean_src:
                continue
            candidates.append({
                "clean_source":  clean_src,
                "broken_source": broken_src,
                "punct_type":    ptype,
            })

    print(f"\nTotal candidate pairs: {len(candidates)}")

    # Translate both sides
    tok, model = load_mt(device)
    clean_srcs  = [c["clean_source"]  for c in candidates]
    broken_srcs = [c["broken_source"] for c in candidates]

    print("\nTranslating clean sources...")
    mt_clean = translate_batch(tok, model, clean_srcs, device)
    print("\nTranslating broken sources...")
    mt_broken = translate_batch(tok, model, broken_srcs, device)

    # Free MT model before loading LaBSE (memory management)
    del tok, model
    torch.cuda.empty_cache()

    # LaBSE filter
    print("\nLoading LaBSE for filtering...")
    labse = SentenceTransformer("sentence-transformers/LaBSE", device=device)
    emb_clean  = labse.encode(mt_clean,  batch_size=LABSE_BATCH,
                              convert_to_tensor=True, normalize_embeddings=True,
                              show_progress_bar=True)
    emb_broken = labse.encode(mt_broken, batch_size=LABSE_BATCH,
                              convert_to_tensor=True, normalize_embeddings=True,
                              show_progress_bar=True)
    cosines = (emb_clean * emb_broken).sum(dim=1).cpu().numpy()

    # Build complete dataset with all cosines
    all_rows = []
    for i, c in enumerate(candidates):
        all_rows.append({
            **c,
            "mt_clean":  mt_clean[i],
            "mt_broken": mt_broken[i],
            "labse_similarity": float(cosines[i]),
        })
    df_all = pd.DataFrame(all_rows)

    # Save main KEPT set (< 0.98)
    df_keep = df_all[df_all["labse_similarity"] < THRESHOLD].copy()
    df_drop = df_all[df_all["labse_similarity"] >= THRESHOLD].copy()

    df_keep.to_csv("data/synthetic_pairs_filtered.csv", index=False)
    df_drop.to_csv("data/synthetic_pairs_identical.csv", index=False)
    df_all.to_csv("data/synthetic_pairs_all.csv", index=False)  # everything, with similarity column

    # Threshold analysis
    print(f"\n{'='*70}")
    print(f"FILTER RESULTS (main threshold: cosine < {THRESHOLD})")
    print(f"{'='*70}")
    print(f"Total candidates: {len(df_all)}")
    print(f"Kept (<0.98):     {len(df_keep)}  ({len(df_keep)/len(df_all)*100:.1f}%)")
    print(f"Dropped (>=0.98): {len(df_drop)}  ({len(df_drop)/len(df_all)*100:.1f}%)")

    print(f"\n{'='*70}")
    print(f"COSINE SIMILARITY DISTRIBUTION (for future stricter filtering)")
    print(f"{'='*70}")
    buckets = [
        ("< 0.70", len(df_all[df_all["labse_similarity"] < 0.70])),
        ("< 0.80", len(df_all[df_all["labse_similarity"] < 0.80])),
        ("< 0.85", len(df_all[df_all["labse_similarity"] < 0.85])),
        ("< 0.90", len(df_all[df_all["labse_similarity"] < 0.90])),
        ("< 0.95", len(df_all[df_all["labse_similarity"] < 0.95])),
        ("< 0.98", len(df_all[df_all["labse_similarity"] < 0.98])),
        ("< 0.99", len(df_all[df_all["labse_similarity"] < 0.99])),
    ]
    for label, count in buckets:
        pct = count/len(df_all)*100
        print(f"  cosine {label}: {count:6d}  ({pct:5.1f}%)")

    print(f"\n  cosine mean:   {df_all['labse_similarity'].mean():.4f}")
    print(f"  cosine median: {df_all['labse_similarity'].median():.4f}")
    print(f"  cosine std:    {df_all['labse_similarity'].std():.4f}")

    print(f"\n{'='*70}")
    print(f"KEPT (< 0.98) PER PUNCT TYPE")
    print(f"{'='*70}")
    print(df_keep["punct_type"].value_counts())

    print(f"\n{'='*70}")
    print(f"ALL DATA PER PUNCT TYPE (regardless of filter)")
    print(f"{'='*70}")
    print(df_all["punct_type"].value_counts())

    print(f"\nFiles saved:")
    print(f"  data/synthetic_pairs_filtered.csv  (kept, cosine < 0.98)")
    print(f"  data/synthetic_pairs_identical.csv (dropped, cosine >= 0.98)")
    print(f"  data/synthetic_pairs_all.csv       (everything, for custom filtering)")

if __name__ == "__main__":
    main()
