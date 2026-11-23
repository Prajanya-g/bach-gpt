#!/bin/bash
#SBATCH --job-name=rl-04-grpo
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --array=0-17
#SBATCH --output=logs/rl_04_grpo_%A_%a.out
# GRPO with verifiable rewards. 6 configs x 3 seeds.
# Run ONE config first to check throughput:  sbatch --array=0 slurm/rl/04_grpo.slurm
source slurm/rl/_env.sh
CONFIGS=(
  "grpo        "                                              # GRPO: std-norm adv, KL 0.02
  "drgrpo      --adv-norm none"                               # Dr. GRPO: no std normalisation
  "dapo        --adv-norm none --clip-high 0.28 --drop-flat-groups --kl-beta 0"   # DAPO-style
  "grpo_kl0    --kl-beta 0"                                   # no KL leash
  "grpo_kl01   --kl-beta 0.1"                                 # strong KL leash
  "grpo_nogate --reward-mode no_gate"                         # reward-hacking ablation
)
i=$(( SLURM_ARRAY_TASK_ID % ${#CONFIGS[@]} ))
seed=$(( SLURM_ARRAY_TASK_ID / ${#CONFIGS[@]} ))
set -- ${CONFIGS[$i]}; name=$1; shift
python3 src/rl_grpo.py $COMMON "$@" --iters ${ITERS:-600} --seed $seed --out runs/${name}_s${seed}
