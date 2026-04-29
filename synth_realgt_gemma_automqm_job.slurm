#!/bin/bash
#SBATCH --job-name=rgt_gemma_automqm
#SBATCH --output=slurm_logs/rgt_gemma_automqm_%j.out
#SBATCH --error=slurm_logs/rgt_gemma_automqm_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --mem=48G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env
cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export METRIC_KEY=gemma_automqm

python scripts/synth_score_llm_generic.py
