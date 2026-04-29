#!/bin/bash
#SBATCH --job-name=synth_cometkiwi23xl
#SBATCH --output=slurm_logs/synth_cometkiwi23xl_%j.out
#SBATCH --error=slurm_logs/synth_cometkiwi23xl_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=48G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env
cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export METRIC_KEY=cometkiwi23xl

python scripts/synth_score_qe_generic.py
