#!/bin/bash
#SBATCH --job-name=train_indiccomet
#SBATCH --output=slurm_logs/train_indiccomet_%j.out
#SBATCH --error=slurm_logs/train_indiccomet_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=32G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env

cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

nvidia-smi
echo "---"

python scripts/train_indic_comet.py
