#!/bin/bash
#SBATCH --job-name=m2m100_translate
#SBATCH --output=slurm_logs/translate_%j.out
#SBATCH --error=slurm_logs/translate_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=16G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env

cd ~/RND/indic_comet_robustness

nvidia-smi
echo "---"

python scripts/generate_translations.py
