"""
COMET-DA + xCOMET-XL (ref mode) + Indic-COMET on synthetic data with real Samanantar gt.
"""
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, kendalltau
from comet import download_model, load_from_checkpoint

DATA = "data/synthetic_v095_realgt.csv"

def safe_corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan"), float("nan")
    return pearsonr(x, y)[0], spearmanr(x, y)[0], kendalltau(x, y)[0]

def report(name, b, c):
    drop = np.mean(c) - np.mean(b)
    p, s, k = safe_corr(np.array(b), np.array(c))
    print(f"\n{name}:")
    print(f"  broken={np.mean(b):.4f}  clean={np.mean(c):.4f}  drop={drop:.4f}")
    print(f"  P={p:.4f}  S={s:.4f}  K={k:.4f}")
    return np.mean(b), np.mean(c), drop, p, s, k

def main():
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} rows from {DATA}")
    out_df = df.copy()
    summary = []

    data_b = [{"src": r["clean_source"], "mt": r["mt_broken"], "ref": r["gt"]} for _, r in df.iterrows()]
    data_c = [{"src": r["clean_source"], "mt": r["mt_clean"],  "ref": r["gt"]} for _, r in df.iterrows()]

    # ===== COMET-DA =====
    print("\nLoading COMET-DA...")
    p1 = download_model("Unbabel/wmt22-comet-da")
    cm = load_from_checkpoint(p1)
    print("  Scoring broken...")
    rb = cm.predict(data_b, batch_size=8, gpus=1)
    print("  Scoring clean...")
    rc = cm.predict(data_c, batch_size=8, gpus=1)
    out_df["comet_broken"] = rb.scores
    out_df["comet_clean"]  = rc.scores
    summary.append(("COMET-DA",) + report("COMET-DA", rb.scores, rc.scores))
    del cm; torch.cuda.empty_cache()

    # ===== xCOMET-XL ref =====
    print("\nLoading xCOMET-XL...")
    p2 = download_model("Unbabel/XCOMET-XL")
    xc = load_from_checkpoint(p2)
    print("  Scoring broken...")
    rb2 = xc.predict(data_b, batch_size=4, gpus=1)
    print("  Scoring clean...")
    rc2 = xc.predict(data_c, batch_size=4, gpus=1)
    out_df["xcomet_ref_broken"] = rb2.scores
    out_df["xcomet_ref_clean"]  = rc2.scores
    summary.append(("xCOMET-XL-ref",) + report("xCOMET-XL-ref", rb2.scores, rc2.scores))
    del xc; torch.cuda.empty_cache()

    # ===== Indic-COMET =====
    print("\nLoading Indic-COMET...")
    indic_ckpt = "data/indic_comet_ckpt/checkpoints/indic-comet-epoch=5-val_kendall=0.470.ckpt"
    ic = load_from_checkpoint(indic_ckpt)
    print("  Scoring broken...")
    rb3 = ic.predict(data_b, batch_size=8, gpus=1)
    print("  Scoring clean...")
    rc3 = ic.predict(data_c, batch_size=8, gpus=1)
    out_df["indic_comet_broken"] = rb3.scores
    out_df["indic_comet_clean"]  = rc3.scores
    summary.append(("Indic-COMET",) + report("Indic-COMET", rb3.scores, rc3.scores))

    out_df.to_csv("scores/synth_realgt_refbased_comet.csv", index=False)

    print(f"\n{'='*80}\nSUMMARY (synthetic data, real Samanantar gt)\n{'='*80}")
    sdf = pd.DataFrame(summary, columns=["metric","broken","clean","drop","pearson","spearman","kendall"]).round(4)
    print(sdf.to_string(index=False))
    print(f"\nSaved to scores/synth_realgt_refbased_comet.csv")

if __name__ == "__main__":
    main()
