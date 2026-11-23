#!/bin/bash
#SBATCH --job-name=rl-03-dpo
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/rl_03_dpo_%A_%a.out
# Offline preference optimisation on verifier-ranked pairs. 4 configs x 3 seeds.
source slurm/rl/_env.sh
CONFIGS=(
  "dpo   --loss dpo  --beta 0.1"
  "ipo   --loss ipo  --beta 0.1"
  "rdpo  --loss rdpo --beta 0.1 --alpha 0.005"
  "dpo_b05 --loss dpo --beta 0.5"
)
i=$(( SLURM_ARRAY_TASK_ID % ${#CONFIGS[@]} ))
seed=$(( SLURM_ARRAY_TASK_ID / ${#CONFIGS[@]} ))
set -- ${CONFIGS[$i]}; name=$1; shift
python3 src/rl_dpo.py $COMMON --data runs/dpo_data/samples.pt "$@" --seed $seed --out runs/${name}_s${seed}
