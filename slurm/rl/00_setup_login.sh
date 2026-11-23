#!/bin/bash
# Run ONCE on a login node (it needs internet; compute nodes run offline).
#   ROOT=/scratch/$USER/bach-gpt bash slurm/rl/00_setup_login.sh
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/bach-gpt}
cd "$ROOT"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt torch transformers sentence-transformers datasets pytest

# 1. Checkpoints (compound GPT, compound CLAP, prefix projector)
huggingface-cli download Prajanya23/Coda \
  checkpoints/compound_best.pt checkpoints/clap_compound_best.pt checkpoints/prefix_projector_best.pt \
  --local-dir hf_ckpt

# 2. MidiCaps captions + attributes (metadata only, 428 MB; RL needs no MIDI files)
mkdir -p data
huggingface-cli download amaai-lab/MidiCaps train.json --repo-type dataset --local-dir data
mv -f data/train.json data/midicaps_train.json

# 3. Warm the HF cache for the CLAP text tower so compute nodes can load it offline
python3 - <<'EOF'
import sys; sys.path.insert(0, "src")
import torch, rl_policy as P
c = P.load_components("hf_ckpt/checkpoints/compound_best.pt",
                      "hf_ckpt/checkpoints/clap_compound_best.pt",
                      "hf_ckpt/checkpoints/prefix_projector_best.pt", torch.device("cpu"))
print("loaded; block_size =", c.base_gpt.config.block_size,
      "params =", sum(p.numel() for p in c.base_gpt.parameters()))
print("prefix shape:", tuple(c.prefix(["A calm piano piece in C major."], torch.device("cpu")).shape))
EOF

# 4. Prompt set sanity check + unit tests
python3 - <<'EOF'
import sys; sys.path.insert(0, "src")
import rl_common as C
tr = C.load_prompts("data/midicaps_train.json", "train")
ev = C.load_prompts("data/midicaps_train.json", "eval")
print(f"train prompts {len(tr)}  eval prompts {len(ev)}")
print("example:", ev[0].caption[:120], ev[0].target)
EOF
python3 -m pytest tests -q
echo "Setup OK. Next: sbatch --account=<your-account> slurm/rl/01_baseline.slurm"
