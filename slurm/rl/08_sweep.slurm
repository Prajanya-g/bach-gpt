#!/bin/bash
#SBATCH --job-name=rl-08-sweep
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rl_08_sweep_%j.out
# Decoding check: the base model and a main-config GRPO model, each sampled at
# T=1 (as trained) and at T=0.9 / top-k 30 / top-p 0.95, on the same 128 captions x 8.
source slurm/rl/_env.sh
E="--split eval --n-prompts 128 --n 8 --batch 256 --save-midi 0"
D="--temperature 0.9 --top-k 30 --top-p 0.95"
CK=${CK:-runs/grpo_main_s1/policy_final.pt}
[ -f "$CK" ] || CK=runs/grpo_s0/policy_final.pt
echo "GRPO checkpoint: $CK"
python3 src/rl_generate.py $COMMON $E    --out runs/sweep_base_t1
python3 src/rl_generate.py $COMMON $E $D --out runs/sweep_base_t09
python3 src/rl_generate.py $COMMON $E    --policy-ckpt $CK --out runs/sweep_grpo_t1
python3 src/rl_generate.py $COMMON $E $D --policy-ckpt $CK --out runs/sweep_grpo_t09
python3 - <<'PY'
import json
for r in ["sweep_base_t1", "sweep_base_t09", "sweep_grpo_t1", "sweep_grpo_t09"]:
    d = json.load(open(f"runs/{r}/summary.json"))
    print(f"SWEEP {r:15s} reward={d['reward']:.3f} key={d['key_exact']:.3f} inst={d['instruments']:.3f} valid={d['valid']:.3f} entropy={d['pc_entropy']:.2f}")
PY
