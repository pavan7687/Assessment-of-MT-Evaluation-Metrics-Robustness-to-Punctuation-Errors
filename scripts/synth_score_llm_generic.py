"""
Generic LLM-judge smart-vs-dumb scorer for synthetic data.
Supports: qwen_gemba | qwen_automqm | qwen14b_automqm | gemma_gemba | gemma_automqm

Features:
  - Checkpoints after each condition (saves CSV)
  - Auto-resume: skips conditions where all scores already exist in CSV
  - Reports Pearson / Spearman / Kendall
"""
import os, re, sys, json, random, math
import pandas as pd
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, kendalltau
from transformers import AutoTokenizer, AutoModelForCausalLM

DATA_PATH = "data/synthetic_v095_realgt.csv"
METRIC = os.environ.get("METRIC_KEY", "qwen_gemba")

# ---------- Metric configs ----------
CONFIGS = {
    "qwen_gemba": {
        "name":        "Qwen GEMBA (7B)",
        "model":       "Qwen/Qwen2.5-7B-Instruct",
        "type":        "gemba",
        "col_prefix":  "qwen_gemba",
    },
    "qwen_automqm": {
        "name":        "Qwen AutoMQM v3 (7B)",
        "model":       "Qwen/Qwen2.5-7B-Instruct",
        "type":        "automqm",
        "col_prefix":  "qwen_automqm",
    },
    "qwen14b_automqm": {
        "name":        "Qwen AutoMQM v3 (14B)",
        "model":       "Qwen/Qwen2.5-14B-Instruct",
        "type":        "automqm",
        "col_prefix":  "qwen14b_automqm",
    },
    "gemma_gemba": {
        "name":        "Gemma GEMBA (9B)",
        "model":       "google/gemma-2-9b-it",
        "type":        "gemba",
        "col_prefix":  "gemma_gemba",
    },
    "gemma_automqm": {
        "name":        "Gemma AutoMQM v3 (9B)",
        "model":       "google/gemma-2-9b-it",
        "type":        "automqm",
        "col_prefix":  "gemma_automqm",
    },
}

# ---------- Prompts ----------
GEMBA_PROMPT = """Score the following translation from English to Marathi on a continuous scale from 0 to 100, where a score of zero means "no meaning preserved" and a score of one hundred means "perfect meaning and grammar".

English source: {src}
Marathi translation: {mt}

Respond with a single integer score between 0 and 100 and nothing else."""

AUTOMQM_SYSTEM = "You are a strict MQM (Multidimensional Quality Metrics) translation error annotator. You always respond with only a JSON object and nothing else."

AUTOMQM_USER = """You will evaluate the quality of a Marathi translation of an English source.

First, judge the OVERALL quality of the translation on a 0-100 scale:
  0   = translation has NOTHING to do with the source (wrong language, wrong topic, random text)
  50  = partial match, many severe problems
  100 = perfect meaning and grammar

Then list specific errors in the Marathi translation.

SPECIAL RULE: If overall_score < 40, the translation is fundamentally broken (wrong meaning entirely, or unrelated to source). In this case, you MUST mark the entire Marathi translation as ONE critical error with severity "critical". Do NOT return an empty errors list when overall_score < 40.

Return ONLY a JSON object with this exact structure:
{{
  "overall_score": <integer 0-100>,
  "errors": [
    {{"text": "<span from Marathi>", "severity": "minor"|"major"|"critical", "category": "accuracy"|"fluency"|"style"|"terminology"}}
  ]
}}

Example 1 (perfect):
English: "The cat sat on the mat."
Marathi: "मांजर चटईवर बसले."
Output: {{"overall_score": 100, "errors": []}}

Example 2 (minor error):
English: "Please call me tomorrow."
Marathi: "कृपया आज मला फोन करा."
Output: {{"overall_score": 75, "errors": [{{"text": "आज", "severity": "major", "category": "accuracy"}}]}}

Example 3 (unrelated):
English: "The weather is nice today."
Marathi: "मुख्यमंत्र्यांनी नवीन योजना जाहीर केली."
Output: {{"overall_score": 5, "errors": [{{"text": "मुख्यमंत्र्यांनी नवीन योजना जाहीर केली", "severity": "critical", "category": "accuracy"}}]}}

Now evaluate:
English source: {src}
Marathi translation: {mt}
Output:"""

SEV_WEIGHT = {"minor": 1, "major": 5, "critical": 10}

# ---------- Parsers ----------
def parse_gemba(text):
    if not text: return None
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m: return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None

def parse_automqm_v3(text):
    if not text: return None
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    obj = None
    try:
        obj = json.loads(text.strip())
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try: obj = json.loads(m.group(0))
            except Exception: pass
    if not isinstance(obj, dict): return None
    overall = obj.get("overall_score")
    errors = obj.get("errors", [])
    if not isinstance(errors, list): errors = []
    if not isinstance(overall, (int, float)) or not (0 <= overall <= 100):
        overall = None
    penalty = 0
    for e in errors:
        if isinstance(e, dict):
            sev = str(e.get("severity", "minor")).lower()
            penalty += SEV_WEIGHT.get(sev, 1)
    penalty = min(penalty, 100)
    err_score = max(0, 100 - penalty)
    return err_score if overall is None else min(overall, err_score)

# ---------- Generation ----------
def generate_gemba(tokenizer, model, src, mt):
    user = GEMBA_PROMPT.format(src=src if src else "(empty)", mt=mt)
    msgs = [{"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

def generate_automqm(tokenizer, model, src, mt, is_gemma=False):
    user = AUTOMQM_USER.format(src=src if src else "(empty)", mt=mt)
    if is_gemma:
        # Gemma doesn't support system role in chat template
        msgs = [{"role": "user", "content": user}]
    else:
        msgs = [
            {"role": "system", "content": AUTOMQM_SYSTEM},
            {"role": "user", "content": user},
        ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=500, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

# ---------- Scoring orchestration ----------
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

def score_condition(tokenizer, model, pairs, cfg):
    scores = []
    is_gemma = "gemma" in cfg["model"].lower()
    is_automqm = cfg["type"] == "automqm"
    for i, (s, m) in enumerate(pairs):
        if is_automqm:
            raw = generate_automqm(tokenizer, model, s, m, is_gemma=is_gemma)
            score = parse_automqm_v3(raw)
        else:
            raw = generate_gemba(tokenizer, model, s, m)
            score = parse_gemba(raw)
        scores.append(score)
        if (i+1) % 50 == 0 or i == len(pairs)-1:
            parsed = sum(1 for v in scores if v is not None)
            print(f"  {i+1}/{len(pairs)}  parsed={parsed}", flush=True)
    return scores

def safe_corr(x, y):
    x_arr = np.array([v for v in x if v is not None], dtype=float)
    y_arr = np.array([v for v in y if v is not None], dtype=float)
    # align: use only indices where both are non-None
    both = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(both) < 3:
        return float("nan"), float("nan"), float("nan")
    xs = np.array([p[0] for p in both], dtype=float)
    ys = np.array([p[1] for p in both], dtype=float)
    if np.std(xs) == 0 or np.std(ys) == 0:
        return float("nan"), float("nan"), float("nan")
    return pearsonr(xs, ys)[0], spearmanr(xs, ys)[0], kendalltau(xs, ys)[0]

def main():
    if METRIC not in CONFIGS:
        print(f"Unknown METRIC_KEY: {METRIC}")
        print(f"Must be one of: {list(CONFIGS.keys())}")
        sys.exit(1)
    cfg = CONFIGS[METRIC]

    # Load data (or resume from existing CSV)
    out_path = f"scores/synth_v095_realgt_{cfg['col_prefix']}_smart.csv"
    if os.path.exists(out_path):
        df = pd.read_csv(out_path)
        print(f"Resuming from existing {out_path}")
    else:
        df = pd.read_csv(DATA_PATH)
        print(f"Starting fresh from {DATA_PATH}")
    print(f"Loaded {len(df)} rows")

    print(f"\n{'='*70}\n{cfg['name'].upper()}\n{'='*70}")
    print(f"Loading {cfg['model']}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16,
                                                  device_map="auto")
    model.eval()

    conditions = build_conditions(df)
    CONDS = ["A", "B", "C", "D", "random", "empty"]

    for cond in CONDS:
        col = f"{cfg['col_prefix']}_{cond}"
        # Resume check
        if col in df.columns:
            valid = df[col].notna().sum()
            if valid == len(df):
                print(f"\nSkipping {cond} — already complete ({valid}/{len(df)} valid)")
                continue
            else:
                print(f"\n{cond} partially complete ({valid}/{len(df)}), redoing...")
        print(f"\nScoring QE_{cond}: {condition_label_text(cond)}...", flush=True)
        srcs, mts = conditions[cond]
        scores = score_condition(tokenizer, model, list(zip(srcs, mts)), cfg)
        df[col] = scores
        df.to_csv(out_path, index=False)  # CHECKPOINT
        print(f"  saved to {out_path}")

    # Final report
    print(f"\n{'='*70}")
    print(f"{cfg['name']} SMART vs DUMB RESULTS")
    print('='*70)

    scores = {c: df[f"{cfg['col_prefix']}_{c}"].tolist() for c in CONDS}
    def safe_mean(x):
        x = [v for v in x if v is not None and not pd.isna(v)]
        return float(np.mean(x)) if x else float("nan")

    print("\n--- Mean Scores ---")
    for c in CONDS:
        print(f"QE_{c:6s}  {safe_mean(scores[c]):.4f}")

    print("\n--- Correlations with QE_A (Pearson / Spearman / Kendall) ---")
    for comp, X in [("QE_C", "C"), ("QE_B", "B"), ("QE_random", "random"), ("QE_empty", "empty")]:
        p, s, k = safe_corr(scores["A"], scores[X])
        print(f"QE_A vs {comp:14s}  P={p:.4f}  S={s:.4f}  K={k:.4f}")

    A_mean = safe_mean(scores["A"])
    B_mean = safe_mean(scores["B"])
    R_mean = safe_mean(scores["random"])
    E_mean = safe_mean(scores["empty"])

    print(f"\n--- Smart vs Dumb Analysis ---")
    print(f"Score drop with random source: {A_mean - R_mean:.4f}")
    print(f"Score drop with empty source:  {A_mean - E_mean:.4f}")
    tol = 2.0  # 0-100 scale
    print(">> Model READS the source" if (A_mean - R_mean) >= tol else ">> Model IGNORES source")
    print(f"\nQE_B mean: {B_mean:.4f}   QE_A mean: {A_mean:.4f}")
    print(">> Evidence for SMART" if B_mean >= A_mean - tol else ">> Evidence for DUMB")

    valid = sum(1 for a, b in zip(scores["A"], scores["B"])
                if a is not None and b is not None and not pd.isna(a) and not pd.isna(b))
    gt_higher = sum(1 for a, b in zip(scores["A"], scores["B"])
                    if a is not None and b is not None
                    and not pd.isna(a) and not pd.isna(b) and b >= a)
    print(f"Sentences where gt >= mt_broken: {gt_higher}/{valid}")
    print(f"\nScores saved to {out_path}")

def condition_label_text(cond):
    return {
        "A": "broken_src + mt_broken",
        "B": "broken_src + gt (pseudo=mt_clean)",
        "C": "clean_src + mt_broken",
        "D": "clean_src + gt",
        "random": "random_src + mt_broken",
        "empty": "empty_src + mt_broken",
    }[cond]

if __name__ == "__main__":
    main()
