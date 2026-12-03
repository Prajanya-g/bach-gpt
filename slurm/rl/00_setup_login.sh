#!/bin/bash
# Run ONCE on a login node (it needs internet; compute nodes run offline).
#   ROOT=/scratch/$USER/bach-gpt bash slurm/rl/00_setup_login.sh
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/bach-gpt}
cd "$ROOT"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
sed -i 's/^music21>=9.0/music21>=8.0/' requirements.txt   # cluster Python is 3.9
pip install -q -r requirements.txt torch transformers sentence-transformers datasets pytest matplotlib

# 1. Checkpoints (compound GPT, compound CLAP, prefix projector)
huggingface-cli download Prajanya23/Coda \
  checkpoints/compound_best.pt checkpoints/clap_compound_best.pt checkpoints/prefix_projector_best.pt \
  --local-dir hf_ckpt

# 2. MidiCaps captions + attributes (metadata only, 428 MB; RL needs no MIDI files)
mkdir -p data
huggingface-cli download amaai-lab/MidiCaps train.json --repo-type dataset --local-dir data
[ -f data/train.json ] && mv -f data/train.json data/midicaps_train.json

# 3. The heavy steps (model load, prompt prep, tests) need more memory than the
#    interactive node has; they run as a CPU batch job:
echo "Downloads OK. Next: sbatch --account=<ACCOUNT> slurm/rl/00b_prep.slurm"
