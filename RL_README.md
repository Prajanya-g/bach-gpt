# RL with verifiable rewards for text-to-MIDI

RL class project (Sherry Yang, Fall 2026). Fine-tunes the text-conditioned
CompoundGPT with GRPO, DPO, IPO and R-DPO against a verifier that checks the
caption's key and instruments, and compares against best-of-N.

## What's here

| File | What it does |
|---|---|
| `src/rewards.py` | Verifier: key (Aarden-Essen, = music21 default, 98% agreement on Bach chorales), instrument-family F1, validity gate |
| `src/rl_policy.py` | KV-cached batched sampler, exact per-step log-probs, loading (policy is a deep copy; CLAP keeps the original weights) |
| `src/rl_common.py` | MidiCaps prompts + targets, parallel reward pool, best-of-N estimator, reward modes |
| `src/rl_generate.py` | Sample N per prompt, score, save; = evaluation, best-of-N baseline, DPO data |
| `src/rl_dpo.py` | DPO / IPO / R-DPO on verifier-ranked pairs |
| `src/rl_grpo.py` | GRPO (+ Dr. GRPO / DAPO variants, KL, reward-hacking ablation) |
| `src/rl_report.py` | One results table (mean ± sd over seeds) + training curves |
| `src/rl_independent_eval.py` | Re-scores saved samples with checks the reward never saw: CLAP caption retrieval and a second key detector |
| `slurm/rl/` | Setup + one job per stage |
| `tests/` | 42 tests: verifier, log-prob exactness, GRPO raises a toy reward, end-to-end script runs |

## Design decisions worth knowing

- **Tempo and time signature are not rewarded.** The compound tokenizer drops those tokens and
  `decode_compound` renders everything at 4/4, 120 BPM, so the policy cannot control them.
  Say so in the write-up.
- **Action = canonical step.** Inactive axes for a step type are set to sentinels and excluded from the
  log-prob, so `log pi(step)` is exact and rollouts stay on the training distribution.
  `test_sampler_logp_equals_teacher_forced_logp` checks the sampler and training log-probs agree to 1e-4.
- **Post-processing is part of the reward**, not the policy (truncate to last bar, drop pitch bends),
  so no steps are masked out of the gradient.
- **RL needs no MIDI files**, only MidiCaps captions + attributes (`train.json`, 428 MB).
- **Eval prompts** = 512 from MidiCaps' official `test_set`, minus any file in `data/midicaps_50k.jsonl`
  (the captions the prefix projector was trained on), if that file exists.

## Run order (from the repo root on the cluster)

```bash
ROOT=/scratch/$USER/bach-gpt bash slurm/rl/00_setup_login.sh          # login node, once
sbatch --account=<ACCOUNT> slurm/rl/01_baseline.slurm                 # base model numbers
sbatch --account=<ACCOUNT> slurm/rl/02_dpo_data.slurm                 # base samples for DPO pairs
sbatch --account=<ACCOUNT> --array=0 slurm/rl/04_grpo.slurm           # ONE GRPO run first: check curves
# once 02 is done and grpo_s0 looks healthy:
sbatch --account=<ACCOUNT> slurm/rl/03_dpo.slurm                      # 4 configs x 3 seeds
sbatch --account=<ACCOUNT> --array=1-17 slurm/rl/04_grpo.slurm        # remaining GRPO grid
sbatch --account=<ACCOUNT> slurm/rl/05_eval.slurm                     # eval everything + report
```

Submit from the repo root (log paths are relative). Partition is `c12m85-a100-1` as in the existing
scripts; change it if your allocation uses another.

## Experiments

| Config | What it tests |
|---|---|
| `base_eval_t1`, `base_eval_t09` | Base model at RL sampler settings and at the original decoding settings; best-of-1..16 curve |
| `dpo`, `dpo_b05` | Offline DPO on verifier-ranked pairs; beta 0.1 vs 0.5 |
| `ipo` | IPO: does the bounded loss avoid DPO's overconfidence / likelihood displacement? |
| `rdpo` | R-DPO length penalty: does length drift appear, and does it fix it? |
| `grpo` | GRPO, std-normalised advantages, KL 0.02 (main method) |
| `drgrpo` | Dr. GRPO: mean-only advantages |
| `dapo` | DAPO-style: clip-higher, drop flat groups, token-level loss, no KL |
| `grpo_kl0`, `grpo_kl01` | KL leash off / strong: reward vs. drift trade-off |
| `grpo_nogate` | Validity gate removed: the reward-hacking demonstration |
| `grpo_main_s1`, `_s2` (`06_seeds`) | Extra seeds of the main config (lr 1e-5, 16 captions x 8, 500 iters) |
| `grpo_prefix_plr*_s*` (`07_prefix`) | Same config with the prefix projector trained too (`--train-prefix`), paired by seed with `06_seeds`: is the frozen conditioning layer the ceiling? |

What to watch in the logs: `eval_reward`, `eval_valid` (falling = hacking), `kl`,
`eval_length` (R-DPO story), `chosen_logratio` and `rejected_logratio` both falling (likelihood displacement),
`frac_flat_groups` (high = no learning signal).

## GPU budget (300 A100-hours)

Estimates until 01 reports real throughput:

| Stage | Jobs | Est. GPU-h |
|---|---|---|
| 01 baseline | 1 | ~1 |
| 02 DPO data (80k rollouts) | 1 | ~2–3 |
| 03 DPO/IPO/R-DPO | 12 | ~12 |
| 04 GRPO grid (600 iters x 256 rollouts) | 18 | ~40–100 |
| 05 eval | 1 | ~10 |
| **Total** | | **~65–125** |

The remainder covers reruns and a longer GRPO run (`ITERS=2000`) of the best config.

## Local tests

```bash
python -m pytest tests -q        # CPU, ~10 s, no checkpoints needed
```
