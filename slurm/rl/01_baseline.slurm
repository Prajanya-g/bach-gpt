#!/bin/bash
#SBATCH --job-name=rl-01-baseline
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/rl_01_baseline_%j.out
# Base model on 512 held-out prompts x 16 samples, at the RL sampler settings
# (T=1, no truncation) and at the repo's original decoding settings.
# Gives: base attribute accuracy, validity rate, best-of-N curve, throughput.
source slurm/rl/_env.sh
python3 src/rl_generate.py $COMMON --split eval --n 16 --out runs/base_eval_t1
python3 src/rl_generate.py $COMMON --split eval --n 16 --temperature 0.9 --top-k 30 --top-p 0.95 \
        --out runs/base_eval_t09
