#!/bin/bash
#SBATCH --job-name=ckiwi23xxl_test
#SBATCH --output=slurm_logs/ckiwi23xxl_%j.out
#SBATCH --error=slurm_logs/ckiwi23xxl_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=64G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env

cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python scripts/score_cometkiwi23xxl_smart_test.py
