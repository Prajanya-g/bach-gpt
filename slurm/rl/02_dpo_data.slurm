#!/bin/bash
#SBATCH --job-name=rl-02-dpo-data
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=logs/rl_02_dpo_data_%j.out
# 8 base-model samples for each of 10k TRAIN prompts, scored by the verifier.
# DPO/IPO/R-DPO build chosen/rejected pairs from this file.
source slurm/rl/_env.sh
python3 src/rl_generate.py $COMMON --split train --n-prompts 10000 --n 8 --save-midi 0 --out runs/dpo_data
