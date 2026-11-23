#!/bin/bash
#SBATCH --job-name=rl-05-eval
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=logs/rl_05_eval_%j.out
# Same held-out protocol as 01_baseline for every finished run, then one table.
source slurm/rl/_env.sh
for ck in runs/*/policy_final.pt; do
  run=$(basename "$(dirname "$ck")")
  [ -f runs/eval_$run/summary.json ] && continue
  python3 src/rl_generate.py $COMMON --split eval --n 16 --policy-ckpt "$ck" --out runs/eval_$run
done
python3 src/rl_report.py --runs runs --out runs/report
