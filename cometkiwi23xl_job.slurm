#!/bin/bash
#SBATCH --job-name=ckiwi23xl_test
#SBATCH --output=slurm_logs/ckiwi23xl_%j.out
#SBATCH --error=slurm_logs/ckiwi23xl_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env

cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python scripts/score_cometkiwi23xl_smart_test.py
