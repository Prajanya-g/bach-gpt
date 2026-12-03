#!/bin/bash
#SBATCH --job-name=rl-07-prefix
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/rl_07_prefix_%A_%a.out
# Main GRPO config with the prefix projector trained too. Paired by seed with
# 06_seeds (same config, projector frozen): 2 projector learning rates x seeds 1, 2.
source slurm/rl/_env.sh
PLRS=(1e-5 1e-4)
plr=${PLRS[$(( SLURM_ARRAY_TASK_ID % 2 ))]}
s=$(( SLURM_ARRAY_TASK_ID / 2 + 1 ))
name=grpo_prefix_plr${plr}_s$s
python3 src/rl_grpo.py $COMMON --lr 1e-5 --iters 500 --prompts-per-iter 16 --group 8 \
  --train-prefix --prefix-lr $plr --eval-every 50 --save-every 250 --seed $s --out runs/$name
python3 src/rl_generate.py $COMMON --split eval --n-prompts 128 --n 8 --batch 256 \
  --policy-ckpt runs/$name/policy_final.pt --out runs/eval_$name
