# Assessment of MT Evaluation Metrics Robustness to Punctuation Errors

Research project evaluating MT quality estimation (QE) metrics for punctuation-robustness on English to Marathi translation.

**Institution:** IIT Bombay
**Dataset:** thenlpresearcher/test_data_human_validated_eng_mar (Viram, 54 sentences)
**MT System:** M2M100-418M

## Research Question

Do MT QE metrics distinguish between a translation of a broken-punctuation source vs a translation of the intended (clean) source? Which metrics recover user intent vs reward surface-literal translations?

## Metrics Evaluated

### Reference-free (QE) — 12
- CometKiwi-22, CometKiwi-23-XL, CometKiwi-23-XXL
- xCOMET-XL (QE mode)
- MonoTransQuest, SiameseTransQuest
- LaBSE, BARTScore, YiSi-2 (no-SRL)
- GEMBA with Qwen2.5-7B and Gemma-2-9B
- AutoMQM v3 with Qwen2.5-7B, Qwen2.5-14B, Gemma-2-9B

### Reference-based — 10
- BLEU, spBLEU, chrF++, TER, METEOR
- BERTScore, BLEURT-20
- COMET-DA, xCOMET-XL (ref mode), Indic-COMET

## Smart-vs-Dumb Test (QE)

For each QE metric, scores are computed under 6 conditions:
- QE_A = (broken_src, mt_broken) — baseline
- QE_B = (broken_src, gt) — intent recovery test
- QE_C = (clean_src, mt_broken) — punctuation sensitivity
- QE_D = (clean_src, gt) — sanity check
- QE_random = (shuffled_src, mt_broken) — source-reading test
- QE_empty = ("", mt_broken) — extreme source ablation

## Repo Structure

- scripts/ — one scoring script per metric
- *.slurm — SLURM job files for GPU runs
- scores/ — per-metric per-sentence CSV outputs
- translations/ — MT outputs used across the experiment
- data/ — datasets, checkpoints, corpora (excluded from git)

## Status

- 21 metrics complete
- Statistical analyses pending
- Writeup pending
