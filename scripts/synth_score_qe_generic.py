"""
Generic QE smart-vs-dumb scorer for synthetic data.
Reports Pearson, Spearman, AND Kendall correlations.

Select metric via METRIC_KEY env var:
  cometkiwi22 | cometkiwi23xl | cometkiwi23xxl | xcomet_qe |
  monotq | siamesetq | labse | bartscore | yisi2
"""
import os, random, sys, math
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, kendalltau

DATA_PATH = "data/synthetic_v095_realgt.csv"
METRIC = os.environ.get("METRIC_KEY", "cometkiwi22")

def print_header(name):
    print(f"\n{'='*70}")
    print(name.upper())
    print('='*70)

def condition_label(cond):
    return {
        "A": "QE_A: broken_src + mt_broken",
        "B": "QE_B: broken_src + gt (pseudo=mt_clean)",
        "C": "QE_C: clean_src + mt_broken",
        "D": "QE_D: clean_src + gt",
        "random": "QE_random: random_src + mt_broken",
        "empty":  "QE_empty: empty_src + mt_broken",
    }[cond]

def build_conditions(df):
    random.seed(42)
    rand_src = df["sent_written"].tolist()
    random.shuffle(rand_src)
    for i in range(len(rand_src)):
        if rand_src[i] == df["sent_written"].iloc[i]:
            j = (i + 1) % len(rand_src)
            rand_src[i], rand_src[j] = rand_src[j], rand_src[i]
    return {
        "A":      (df["sent_written"].tolist(), df["mt_broken"].tolist()),
        "B":      (df["sent_written"].tolist(), df["gt"].tolist()),
        "C":      (df["sent_meant"].tolist(),   df["mt_broken"].tolist()),
        "D":      (df["sent_meant"].tolist(),   df["gt"].tolist()),
        "random": (rand_src,                    df["mt_broken"].tolist()),
        "empty":  ([""] * len(df),              df["mt_broken"].tolist()),
    }

# ---------- Metric implementations ----------
def score_cometkiwi22(conditions):
    from comet import download_model, load_from_checkpoint
    p = download_model("Unbabel/wmt22-cometkiwi-da")
    mdl = load_from_checkpoint(p)
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
        res = mdl.predict(data, batch_size=16, gpus=1)
        out[cond] = np.array(res.scores)
    return out

def score_cometkiwi23xl(conditions):
    from comet import download_model, load_from_checkpoint
    p = download_model("Unbabel/wmt23-cometkiwi-da-xl")
    mdl = load_from_checkpoint(p)
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
        res = mdl.predict(data, batch_size=8, gpus=1)
        out[cond] = np.array(res.scores)
    return out

def score_cometkiwi23xxl(conditions):
    from comet import download_model, load_from_checkpoint
    p = download_model("Unbabel/wmt23-cometkiwi-da-xxl")
    mdl = load_from_checkpoint(p)
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
        res = mdl.predict(data, batch_size=4, gpus=1)
        out[cond] = np.array(res.scores)
    return out

def score_xcomet_qe(conditions):
    from comet import download_model, load_from_checkpoint
    p = download_model("Unbabel/XCOMET-XL")
    mdl = load_from_checkpoint(p)
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        data = [{"src": s, "mt": m} for s, m in zip(srcs, mts)]
        res = mdl.predict(data, batch_size=4, gpus=1)
        out[cond] = np.array(res.scores)
    return out

def score_monotransquest(conditions):
    from transquest.algo.sentence_level.monotransquest.run_model import MonoTransQuestModel
    mdl = MonoTransQuestModel("xlmroberta", "TransQuest/monotransquest-da-multilingual",
                              num_labels=1, use_cuda=True)
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        pairs = [[s, m] for s, m in zip(srcs, mts)]
        preds, _ = mdl.predict(pairs)
        out[cond] = np.array(preds)
    return out

def score_siamesetransquest(conditions):
    from transquest.algo.sentence_level.siamesetransquest.run_model import SiameseTransQuestModel
    mdl = SiameseTransQuestModel("TransQuest/siamesetransquest-da-multilingual")
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        pairs = [[s, m] for s, m in zip(srcs, mts)]
        preds = mdl.predict(pairs)
        out[cond] = np.array(preds)
    return out

def score_labse(conditions):
    from sentence_transformers import SentenceTransformer
    mdl = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    out = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        srcs_safe = [s if s else " " for s in srcs]
        e1 = mdl.encode(srcs_safe, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
        e2 = mdl.encode(mts,       batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
        out[cond] = np.sum(e1 * e2, axis=1)
    return out

def score_bartscore(conditions):
    from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
    tok = MBart50TokenizerFast.from_pretrained("facebook/mbart-large-50-many-to-many-mmt")
    mdl = MBartForConditionalGeneration.from_pretrained("facebook/mbart-large-50-many-to-many-mmt").to("cuda").eval()
    tok.src_lang = "en_XX"
    tok.tgt_lang = "mr_IN"

    def bart_logprob_batch(sources, targets, batch_size=4):
        out = []
        with torch.no_grad():
            for i in range(0, len(sources), batch_size):
                bs = sources[i:i+batch_size]
                bt = targets[i:i+batch_size]
                bs_safe = [s if s else " " for s in bs]
                bt_safe = [t if t else " " for t in bt]
                enc = tok(bs_safe, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
                with tok.as_target_tokenizer():
                    dec = tok(bt_safe, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
                outputs = mdl(input_ids=enc.input_ids,
                              attention_mask=enc.attention_mask,
                              labels=dec.input_ids)
                logits = outputs.logits
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                tgt_log_probs = log_probs.gather(-1, dec.input_ids.unsqueeze(-1)).squeeze(-1)
                mask = (dec.input_ids != tok.pad_token_id).float()
                sent_scores = (tgt_log_probs * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
                out.extend(sent_scores.cpu().tolist())
        return out

    scores = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        scores[cond] = np.array(bart_logprob_batch(srcs, mts))
    return scores

def score_yisi2(conditions):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    mdl = AutoModel.from_pretrained("xlm-roberta-large").to("cuda").eval()
    LAYER = 8

    # IDF
    def tok_idf(text):
        ids = tok.encode(text, add_special_tokens=False)
        return tok.convert_ids_to_tokens(ids)

    def compute_idf(path):
        from collections import Counter
        N = 0
        df = Counter()
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                N += 1
                for t in set(tok_idf(line)):
                    df[t] += 1
        return {t: math.log((N+1)/(d+1)) + 1.0 for t, d in df.items()}, N

    print("Computing IDF tables...")
    idf_en, N_en = compute_idf("data/idf/en_corpus.txt")
    idf_mr, N_mr = compute_idf("data/idf/mr_corpus.txt")
    fallback = (math.log((N_en+1)/1)+1 + math.log((N_mr+1)/1)+1) / 2

    @torch.no_grad()
    def encode_batch(sents, bs=16):
        out = []
        for i in range(0, len(sents), bs):
            batch = sents[i:i+bs]
            batch = [s if s else " " for s in batch]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
            o = mdl(**enc, output_hidden_states=True).hidden_states[LAYER]
            for j, s in enumerate(batch):
                ids = enc.input_ids[j]
                mask = enc.attention_mask[j]
                keep = [k for k in range(mask.sum().item()) if ids[k].item() not in tok.all_special_ids]
                if not keep:
                    out.append(([], torch.zeros(0, o.size(-1))))
                    continue
                toks = [tok.convert_ids_to_tokens(ids[k].item()) for k in keep]
                emb = torch.nn.functional.normalize(o[j][torch.tensor(keep, device="cuda")], dim=-1).cpu()
                out.append((toks, emb))
        return out

    def yisi2_pair(s_toks, s_emb, m_toks, m_emb):
        if len(s_toks) == 0 or len(m_toks) == 0: return 0.0
        sim = (s_emb @ m_emb.T).numpy()
        m_max = sim.max(axis=0)
        s_max = sim.max(axis=1)
        w_m = np.array([idf_mr.get(t, fallback) for t in m_toks])
        w_s = np.array([idf_en.get(t, fallback) for t in s_toks])
        P = (m_max * w_m).sum() / max(w_m.sum(), 1e-9)
        R = (s_max * w_s).sum() / max(w_s.sum(), 1e-9)
        if P+R == 0: return 0.0
        return 2*P*R/(P+R)

    scores = {}
    for cond, (srcs, mts) in conditions.items():
        print(f"Scoring {condition_label(cond)}...")
        s_enc = encode_batch(srcs)
        m_enc = encode_batch(mts)
        vals = [yisi2_pair(a, b, c, d) for (a, b), (c, d) in zip(s_enc, m_enc)]
        scores[cond] = np.array(vals)
    return scores

METRIC_DISPATCH = {
    "cometkiwi22":    ("CometKiwi-22",      "ckiwi22",    score_cometkiwi22),
    "cometkiwi23xl":  ("CometKiwi-23-XL",   "ckiwi23xl",  score_cometkiwi23xl),
    "cometkiwi23xxl": ("CometKiwi-23-XXL",  "ckiwi23xxl", score_cometkiwi23xxl),
    "xcomet_qe":      ("xCOMET-XL (QE)",    "xcomet",     score_xcomet_qe),
    "monotq":         ("MonoTransQuest",    "monotq",     score_monotransquest),
    "siamesetq":      ("SiameseTransQuest", "siametq",    score_siamesetransquest),
    "labse":          ("LaBSE",             "labse",      score_labse),
    "bartscore":      ("BARTScore",         "bart",       score_bartscore),
    "yisi2":          ("YiSi-2",            "yisi2",      score_yisi2),
}

# ---------- Reporting with all 3 correlation types ----------
def safe_corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), float("nan")
    p = pearsonr(x, y)[0]
    s = spearmanr(x, y)[0]
    k = kendalltau(x, y)[0]
    return p, s, k

def report(name, scores, df):
    A, B, C, D = scores["A"], scores["B"], scores["C"], scores["D"]
    R, E = scores["random"], scores["empty"]

    print(f"\n{'='*70}")
    print(f"{name} SMART vs DUMB TEST RESULTS")
    print('='*70)
    print("\n--- Mean Scores ---")
    print(f"QE_A (broken_src + mt_broken):   {A.mean():.4f}")
    print(f"QE_B (broken_src + gt):          {B.mean():.4f}")
    print(f"QE_C (clean_src + mt_broken):    {C.mean():.4f}")
    print(f"QE_D (clean_src + gt):           {D.mean():.4f}")
    print(f"QE_random (random_src + mt):     {R.mean():.4f}")
    print(f"QE_empty (empty_src + mt):       {E.mean():.4f}")

    print("\n--- Correlations with QE_A (Pearson / Spearman / Kendall) ---")
    for label, X in [("QE_C (broken vs clean src)", C),
                     ("QE_B (mt_broken vs gt)",     B),
                     ("QE_random (vs random src)",  R),
                     ("QE_empty  (vs empty src)",   E)]:
        p, s, k = safe_corr(A, X)
        print(f"QE_A vs {label:30s}  P={p:.4f}  S={s:.4f}  K={k:.4f}")

    drop_r = A.mean() - R.mean()
    drop_e = A.mean() - E.mean()
    print("\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {drop_r:.4f}")
    print(f"Score drop with empty source:  {drop_e:.4f}")
    if max(abs(drop_r), abs(drop_e)) >= max(0.02, abs(A.mean()) * 0.05):
        print(">> Model READS the source")
    else:
        print(">> Model IGNORES the source")

    print(f"\nQE_B (broken_src + gt) mean:       {B.mean():.4f}")
    print(f"QE_A (broken_src + mt_broken) mean: {A.mean():.4f}")
    tol = max(0.02, abs(A.mean()) * 0.02)
    if B.mean() >= A.mean() - tol:
        print(">> Evidence for SMART (recovers user intent)")
    else:
        print(">> Evidence for DUMB (surface matching)")

    gt_higher = int(np.sum(B >= A))
    print(f"Sentences where gt scores >= mt_broken: {gt_higher}/{len(df)}")

def main():
    if METRIC not in METRIC_DISPATCH:
        print(f"Unknown METRIC_KEY: {METRIC}")
        print(f"Must be one of: {list(METRIC_DISPATCH.keys())}")
        sys.exit(1)
    display_name, col_prefix, score_fn = METRIC_DISPATCH[METRIC]

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows")

    conditions = build_conditions(df)
    print_header(display_name)
    scores = score_fn(conditions)

    for cond in ["A", "B", "C", "D", "random", "empty"]:
        df[f"{col_prefix}_{cond}"] = scores[cond]
    out_path = f"scores/synth_v095_realgt_{col_prefix}_smart.csv"
    df.to_csv(out_path, index=False)

    report(display_name, scores, df)
    print(f"\nScores saved to {out_path}")

if __name__ == "__main__":
    main()
