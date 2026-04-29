#!/bin/bash
#SBATCH --job-name=ref_classical
#SBATCH --output=slurm_logs/ref_classical_%j.out
#SBATCH --error=slurm_logs/ref_classical_%j.err
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=16G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate indic_comet_env
cd ~/RND/indic_comet_robustness

python scripts/synth_realgt_refbased_classical.py
