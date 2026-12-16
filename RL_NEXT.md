# Next phase: make this the strongest RL-tuned text-to-MIDI model we can

Brief for a coding agent running on Tomer's Mac (Claude Code in `~/bach-gpt-rl`).
Written 2026-12-16. Read `RL_README.md` first for the code layout.

## Goal

Turn the class project into a result that holds up against published text-to-MIDI
systems: a model that follows the caption's **key, instruments, tempo and time
signature** better than Text2midi and Text2midi-InferAlign on MidiCaps test captions,
measured with their protocol, without losing musical quality. "Best" is only claimed
where a head-to-head number on the same captions supports it.

Budget: **300 A100 GPU-hours total**. Stop and report at 240 used.

## Where things stand (128 held-out MidiCaps test captions x 8 samples, T=1)

| Model | Reward | Exact key | Inst. F1 | Valid | Best-of-8 |
|---|---|---|---|---|---|
| Base (57M CompoundGPT) | 0.29 | 12.7% | 0.56 | 75% | 0.66 |
| DPO | 0.46 | 22.3% | 0.64 | 97% | 0.79 |
| Dr. GRPO (300 it.) | 0.56 | 40.3% | 0.66 | 98% | 0.86 |
| **GRPO (lr 1e-5, 16x8, 500 it.)** | **0.74** | **66.8%** | 0.75 | 99.4% | 0.91 |
| GRPO, no validity gate (250 it.) | 0.68 | 71.9% | 0.75 | 88% | 0.91 |

- Three seeds of the main GRPO config: reward 0.743 / 0.749 / 0.733, exact key 66.8 / 67.6 / 63.9%.
- Checks the reward never saw: caption retrieval top-1 15.8% -> 60.4%; second key detector 12.8% -> 50.9%.
- Original decoding (T=0.9, top-k 30, top-p 0.95): base 0.25, GRPO 0.73.
- Reward plateaus near 0.74 from about iteration 150 in every run.
- Negative so far: unfreezing the prefix projector from the converged checkpoint (lr 5e-5)
  dropped held-out reward 0.75 -> 0.69 in 75 iterations (partial laptop run).
- **Uncollected:** cluster jobs `55103_0..3` (`slurm/rl/07_prefix.slurm`, projector lr {1e-5, 1e-4} x seeds {1, 2}).
  Results, if they finished, are in `runs/eval_grpo_prefix_plr*_s*/summary.json`. `55103_3` was held.
- Throughput on one A100: about 1,600 rollouts/minute at 384 steps, so the main config is roughly 0.7 GPU-hours.

Known limits: the compound tokenizer drops the 1D tokenizer's KEY/METER/TEMPO metadata and
`decode_compound` renders everything at 4/4, 120 BPM, so tempo and meter cannot be controlled
or rewarded today. The base model was trained on a 50k-file sample of MidiCaps.

## Published numbers to beat (checked against the papers on 2026-12-16)

| System | Eval set | CK | CKD | TB | TBT | CLAP | Other |
|---|---|---|---|---|---|---|---|
| Text2midi (272M), AAAI 2025 | 100 test captions | 33.60 | 35.60 | 39.70 | 65.80 | 0.22 | CR 2.31 |
| Text2midi, as re-measured in InferAlign | 50% of test | 13.59 | 16.66 | 29.73 | 60.06 | 0.17 | |
| Text2midi-InferAlign (2025) | 50% of test | 29.80 | 32.54 | 39.41 | 62.59 | 0.22 | |
| MIDI-LLM (1.47B), 2025 | 896 test captions | n/a | n/a | n/a | n/a | 22.1 | FAD 0.173 (Text2midi 0.818) |

Definitions: key and tempo are extracted with music21. CK = exact key; CKD also accepts the
relative major/minor. TB = tempo in the same bin as the ground truth, bin borders
40/60/70/90/110/140/160/210 BPM; TBT also accepts a neighbouring bin. CLAP = LAION-CLAP
similarity between caption and rendered audio.

Our 66.8% exact key is **not yet comparable**: different captions, our own key code
(98% agreement with music21 on Bach chorales), no tempo. Phase 1 fixes that.

## Access and environment

- **Cluster:** NYU Burst through Open OnDemand only. Use the CLI at `~/burst-ood`
  (`./burst --profile rl ...`; read its `README.md` and `skills/nyu-burst-ood/SKILL.md`).
  It needs a running Jupyter session as its command channel and a signed-in session that
  **Tomer imports himself** (`auth-web`). Never ask for, print or move his cookies or password.
  File transfer is capped at 1 MiB: move code with git, bring back small JSON results.
- **Repo on the cluster:** `/scratch/tby208/bach-gpt` (`.venv`, Python 3.9, torch 2.8, checkpoints in
  `hf_ckpt/`, prompts in `data/midicaps_prompts.jsonl`). Submit from the repo root:
  `sbatch --account=<ACCOUNT> slurm/rl/<job>.slurm`. Logs in `logs/`, results in `runs/`.
- **Account:** the class account is `csci_ga_3033_125-2026fa`, but Tomer's user was not on it on Dec 3.
  Jobs so far ran under `csci_ga_3033_135_2026fa`, which belongs to another course, on partition
  `c12m85-a100-1` (the only GPU partition that accepted jobs). Check `sacctmgr show assoc user=tby208`
  first. Use the class account if it now works; otherwise confirm with Tomer before spending more
  than 20 GPU-hours on the other one. Also check when the fall allocations expire.
- **Cluster quirks:** interactive nodes have 2 CPUs and 1.5 GB RAM, so run nothing heavy there
  (CPU prep goes to `n2c48m24`). A100 jobs can sit in `CF` for minutes to hours. Instances with low
  GPU utilisation for 20 minutes are shut down, so keep reward scoring from starving the GPU.
  A job held with "user env retrieval failed" needs `scontrol release <id>`.
- **The Mac:** do not train or sample on it. Earlier attempts ran it out of memory.
- **Git:** branch `rl/verifiable-rewards` on `Prajanya-g/bach-gpt`. Commit as Tomer, push after each
  working change. `python -m pytest tests -q` must stay green; add tests for anything new.

## Ground rules

1. **Dev split first.** Today the in-training evaluation uses 64 of the held-out captions. Carve a
   256-caption dev split out of the training captions and use it for every tuning decision. The 512
   held-out test captions are touched only for final numbers.
2. **Audit leakage.** Confirm the held-out captions' files were not in the 50k files the base model,
   CLAP model and prefix projector were trained on. If some were, drop them and say so.
3. **One change at a time, with seeds.** Any number that goes in the final table has 3 seeds.
4. **Record everything in `RL_LOG.md`:** date, job id, config, GPU-hours, result, and what it means.
   Negative results stay in.
5. **Watch for reward hacking.** A run only counts as better if validity, pitch-class entropy and
   the independent checks do not get worse while the reward goes up.
6. **Never retry a submission blindly.** If an acknowledgement is lost, check the queue first.
7. **At most 4 GPU jobs at once.** Track spend with `sacct -u tby208 -S 2026-12-16 --format=JobID,JobName,Elapsed,AllocTRES,State`.
8. **Report to Tomer at the end of each phase:** ten lines with results, GPU-hours used and the next step.
   Ask before committing more than 40 GPU-hours to a single new direction.

## Phase 0: reconnect and audit (about 2 GPU-hours)

- Confirm cluster access, `git pull` on the cluster, collect the `07_prefix` results and log them.
- Do the dev split, the leakage audit and the account check above.
- Tally GPU-hours used so far.

## Phase 1: make the current result publishable (about 25 GPU-hours)

- Final evaluation on all 512 held-out captions x 16 samples for base, DPO, GRPO.
- Seeds x3 for DPO, Dr. GRPO and the no-gate ablation. KL ablation (0, 0.02, 0.1). IPO and R-DPO.
- Add a filtered-behaviour-cloning baseline (train on the best of 8 base samples per caption): it is the
  obvious cheap alternative to GRPO and reviewers will ask for it.
- Report CK and CKD with music21 itself, alongside our reward.
- **Head-to-head:** run the public Text2midi checkpoint (`amaai-lab/text2midi`) on the same 512 captions and
  score both models with the same code: CK, CKD, instrument F1, validity, LAION-CLAP on rendered audio,
  and FAD if a reference set is practical.

## Phase 2: push the current model (about 40 GPU-hours)

Tune on the dev split, then confirm with 3 seeds:
- Scale GRPO: 64 captions x 16 samples per iteration, 1,500+ iterations, learning-rate decay.
- Sample hard captions more often (low current reward).
- Expert-iteration rounds: GRPO, then distil best-of-N, then GRPO again.
- Revisit projector training with the cluster results in hand.
- Target: single-sample reward above 0.85 and exact key above 80% with validity at 99% and
  pitch-class entropy no lower than 2.7 bits.

## Phase 3: tempo and time signature (about 90 GPU-hours, start with a short design note)

- Tokenizer v2: carry TEMPO and METER from the 1D tokenizer into the compound stream and decode them
  (round-trip tests required).
- Retrain the base model, the CLAP model and the prefix projector with it. Start from the existing
  50k-file recipe (`slurm/overnight_compound_50k.slurm`); scale to all of MidiCaps if throughput allows.
- Extend the verifier: tempo bin (TB/TBT as defined above) and exact time signature. Keep the validity gate.
- GRPO on the four-attribute reward. Report CK, CKD, TB, TBT against the published table.

## Phase 4: transfer the method to a stronger public model (about 60 GPU-hours, spike first)

Spend at most 5 GPU-hours finding out whether GRPO with this verifier can be run on Text2midi (272M)
or on MIDI-LLM (1.47B, with LoRA): are weights public, how fast are rollouts, does it fit in 40 GB.
If it is feasible, this is the most convincing result available: a public model plus our RL beating
its own inference-time alignment. If not, write down why and put the hours into Phase 3.

## Finish (about 15 GPU-hours, the rest is reserve)

- One final table: all systems, same captions, 3 seeds where we trained, published numbers beside ours.
- A blind listening test package: same captions, base vs. best model vs. Text2midi, rendered to audio.
- Update `RL_README.md` and write the results section of the report from `RL_LOG.md`.

## Sources for the published numbers

- Text2midi: https://arxiv.org/abs/2412.16526
- Text2midi-InferAlign: https://arxiv.org/abs/2505.12669
- MIDI-LLM: https://arxiv.org/abs/2511.03942
- MidiCaps: https://arxiv.org/abs/2406.02255
