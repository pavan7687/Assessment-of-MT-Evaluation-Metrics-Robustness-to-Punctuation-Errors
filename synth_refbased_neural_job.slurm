#!/bin/bash
#SBATCH --job-name=ref_neural
#SBATCH --output=slurm_logs/ref_neural_%j.out
#SBATCH --error=slurm_logs/ref_neural_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=24G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env
cd ~/RND/indic_comet_robustness

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python scripts/synth_realgt_refbased_neural.py
