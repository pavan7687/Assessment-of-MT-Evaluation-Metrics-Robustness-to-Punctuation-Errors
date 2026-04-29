"""
BERTScore + BLEURT on synthetic data with real Samanantar gt.
"""
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, kendalltau

DATA = "data/synthetic_v095_realgt.csv"

def safe_corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), float("nan")
    return pearsonr(x, y)[0], spearmanr(x, y)[0], kendalltau(x, y)[0]

def run_bertscore(refs, hyps_b, hyps_c, device):
    from bert_score import BERTScorer
    print("Loading BERTScore...")
    scorer = BERTScorer(model_type="xlm-roberta-large", num_layers=17,
                        lang="mr", device=device, rescale_with_baseline=False)
    print("  Scoring broken...")
    _, _, F_b = scorer.score(hyps_b, refs)
    print("  Scoring clean...")
    _, _, F_c = scorer.score(hyps_c, refs)
    return F_b.cpu().numpy() * 100, F_c.cpu().numpy() * 100

def run_bleurt(refs, hyps_b, hyps_c, device):
    from bleurt_pytorch import BleurtConfig, BleurtForSequenceClassification, BleurtTokenizer
    print("Loading BLEURT-20...")
    tok = BleurtTokenizer.from_pretrained("lucadiliello/BLEURT-20")
    mdl = BleurtForSequenceClassification.from_pretrained("lucadiliello/BLEURT-20").to(device).eval()
    def score(rs, hs, bs=8):
        out = []
        with torch.no_grad():
            for i in range(0, len(rs), bs):
                inputs = tok(rs[i:i+bs], hs[i:i+bs], return_tensors="pt",
                             padding=True, truncation=True, max_length=256).to(device)
                out.extend(mdl(**inputs).logits.flatten().cpu().tolist())
        return np.array(out)
    print("  Scoring broken...")
    sb = score(refs, hyps_b)
    print("  Scoring clean...")
    sc = score(refs, hyps_c)
    return sb, sc

def report(name, b, c):
    drop = c.mean() - b.mean()
    p, s, k = safe_corr(b, c)
    print(f"\n{name}:")
    print(f"  broken={b.mean():.4f}  clean={c.mean():.4f}  drop={drop:.4f}")
    print(f"  P={p:.4f}  S={s:.4f}  K={k:.4f}")
    return b.mean(), c.mean(), drop, p, s, k

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} rows from {DATA}")
    refs = df["gt"].tolist()
    mt_b = df["mt_broken"].tolist()
    mt_c = df["mt_clean"].tolist()

    out_df = df.copy()
    summary = []

    bs_b, bs_c = run_bertscore(refs, mt_b, mt_c, device)
    out_df["bertscore_F1_broken"] = bs_b
    out_df["bertscore_F1_clean"]  = bs_c
    summary.append(("BERTScore-F1",) + report("BERTScore-F1", bs_b, bs_c))

    bl_b, bl_c = run_bleurt(refs, mt_b, mt_c, device)
    out_df["bleurt_broken"] = bl_b
    out_df["bleurt_clean"]  = bl_c
    summary.append(("BLEURT-20",) + report("BLEURT-20", bl_b, bl_c))

    out_df.to_csv("scores/synth_realgt_refbased_neural.csv", index=False)

    print(f"\n{'='*80}\nSUMMARY (synthetic data, real Samanantar gt)\n{'='*80}")
    sdf = pd.DataFrame(summary, columns=["metric","broken","clean","drop","pearson","spearman","kendall"]).round(4)
    print(sdf.to_string(index=False))
    print(f"\nSaved to scores/synth_realgt_refbased_neural.csv")

if __name__ == "__main__":
    main()
