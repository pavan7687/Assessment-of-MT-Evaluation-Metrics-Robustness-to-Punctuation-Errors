#!/bin/bash
#SBATCH --job-name=smart_test
#SBATCH --output=slurm_logs/smart_test_%j.out
#SBATCH --error=slurm_logs/smart_test_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=16G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env

cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python scripts/score_cometkiwi_smart_test.py
