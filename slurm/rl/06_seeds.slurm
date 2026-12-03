#!/bin/bash
#SBATCH --job-name=rl-06-seeds
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --array=1-2
#SBATCH --output=logs/rl_06_seeds_%A_%a.out
# Extra seeds of the main GRPO config (lr 1e-5, 16 captions x 8, 500 iters),
# then the same held-out eval as the Mac runs (128 captions x 8).
source slurm/rl/_env.sh
s=$SLURM_ARRAY_TASK_ID
python3 src/rl_grpo.py $COMMON --lr 1e-5 --iters 500 --prompts-per-iter 16 --group 8 \
  --eval-every 50 --save-every 250 --seed $s --out runs/grpo_main_s$s
python3 src/rl_generate.py $COMMON --split eval --n-prompts 128 --n 8 --batch 256 \
  --policy-ckpt runs/grpo_main_s$s/policy_final.pt --out runs/eval_grpo_main_s$s
