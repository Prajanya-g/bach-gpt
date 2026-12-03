#!/bin/bash
#SBATCH --job-name=rl-00b-prep
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/rl_00b_prep_%j.out
# Heavy half of setup, on a CPU node instead of the small interactive one:
# shrink the caption file, load the model once (caches the CLAP text tower),
# build the prompt sets, run the tests. Run after 00_setup_login.sh downloads.
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/bach-gpt}
cd "$ROOT"
source .venv/bin/activate
mkdir -p logs
echo "prep on $SLURMD_NODENAME at $(date)"; free -g | head -2

python3 src/prep_prompts.py data/midicaps_train.json data/midicaps_prompts.jsonl

python3 - <<'EOF'
import sys; sys.path.insert(0, "src")
import torch, rl_policy as P, rl_common as C
c = P.load_components("hf_ckpt/checkpoints/compound_best.pt",
                      "hf_ckpt/checkpoints/clap_compound_best.pt",
                      "hf_ckpt/checkpoints/prefix_projector_best.pt", torch.device("cpu"))
print("loaded; block_size =", c.base_gpt.config.block_size,
      "params =", sum(p.numel() for p in c.base_gpt.parameters()))
print("prefix shape:", tuple(c.prefix(["A calm piano piece in C major."], torch.device("cpu")).shape))
tr = C.load_prompts("data/midicaps_prompts.jsonl", "train")
ev = C.load_prompts("data/midicaps_prompts.jsonl", "eval")
print(f"train prompts {len(tr)}  eval prompts {len(ev)}")
print("example:", ev[0].caption[:120], ev[0].target)
EOF

python3 -m pytest tests -q
echo "PREP OK"
