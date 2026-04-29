#!/bin/bash
#SBATCH --job-name=synth_qwen_gemba
#SBATCH --output=slurm_logs/synth_qwen_gemba_%j.out
#SBATCH --error=slurm_logs/synth_qwen_gemba_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#SBATCH --mem=48G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env
cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export METRIC_KEY=qwen_gemba

python scripts/synth_score_llm_generic.py
