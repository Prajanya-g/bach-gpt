"""Sample N pieces per prompt, score them, save them, and summarize.

Used for (1) evaluating any model (base or RL checkpoint) on held-out prompts,
(2) the best-of-N baseline, (3) building DPO preference pairs.

  python src/rl_generate.py --split eval --n 16 --out runs/base_eval
  python src/rl_generate.py --split eval --n 16 --policy-ckpt runs/grpo/policy_final.pt --out runs/grpo_eval
  python src/rl_generate.py --split train --n-prompts 8000 --n 8 --out runs/dpo_data
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

import rl_common as C
import rl_policy as P


def main():
    p = C.add_model_args(argparse.ArgumentParser())
    p.add_argument("--split", choices=["eval", "train"], default="eval")
    p.add_argument("--n-prompts", type=int, default=0, help="0 = all prompts in split")
    p.add_argument("--n", type=int, default=16, help="samples per prompt")
    p.add_argument("--policy-ckpt", default=None, help="RL checkpoint; omit to evaluate the base model")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=256, help="rollouts per forward batch")
    p.add_argument("--out", required=True)
    p.add_argument("--save-midi", type=int, default=8, help="write this many example .mid files")
    a = p.parse_args()

    C.seed_all(a.seed)
    dev = C.pick_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    comp = P.load_components(a.gpt_ckpt, a.clap_ckpt, a.prefix_ckpt, dev)
    excl = C.locations_in_jsonl(a.exclude_jsonl) if a.exclude_jsonl else None
    prompts = C.load_prompts(a.prompts, a.split, a.n_eval, excl)
    if a.n_prompts:
        prompts = prompts[: a.n_prompts]
    policy = comp.fresh_policy().eval()
    proj = copy.deepcopy(comp.projector).eval()     # replaced below if the checkpoint trained its own
    if a.policy_ckpt:
        P.load_policy_state(policy, a.policy_ckpt, dev, proj)
    ref = comp.base_gpt if a.policy_ckpt else None
    pool = C.RewardPool(a.reward_workers)

    # Flatten (prompt, sample) pairs, batch them.
    jobs = [(i, j) for i in range(len(prompts)) for j in range(a.n)]
    records = []
    for s in range(0, len(jobs), a.batch):
        chunk = jobs[s:s + a.batch]
        caps = [prompts[i].caption for i, _ in chunk]
        temb = comp.text_emb(caps, dev)
        with torch.no_grad():
            pre = proj(temb)
        ro = P.sample(policy, pre, a.max_steps, a.temperature, a.top_k, a.top_p)
        steps = ro.step_lists()
        scores = pool(steps, [prompts[i].target for i, _ in chunk])
        kl = [None] * len(chunk)
        if ref is not None:
            with torch.no_grad():
                lp_pol = P.sequence_logprob(policy, pre, ro.steps, ro.mask).sum(-1)
                lp_ref = P.sequence_logprob(ref, comp.projector(temb), ro.steps, ro.mask).sum(-1)
            kl = (lp_pol - lp_ref).tolist()        # MC estimate of KL(policy || base)
        for (i, j), st, sc, k, L in zip(chunk, steps, scores, kl, ro.lengths.tolist()):
            sc = dict(sc, length=L)
            if k is not None:
                sc["kl_to_base"] = k
            records.append({"prompt": i, "sample": j, "steps": st, "scores": sc})
        print(f"[gen] {min(s + a.batch, len(jobs))}/{len(jobs)} "
              f"reward={sum(x['reward'] for x in scores) / len(scores):.3f}", flush=True)
    pool.close()

    torch.save({"args": vars(a), "prompts": [(pr.caption, pr.target, pr.location) for pr in prompts],
                "records": records}, out / "samples.pt")

    by_prompt = [[] for _ in prompts]
    for r in records:
        by_prompt[r["prompt"]].append(r["scores"]["reward"])
    summary = {"model": a.policy_ckpt or "base", "split": a.split, "n_prompts": len(prompts),
               "n_per_prompt": a.n, "temperature": a.temperature, "top_k": a.top_k, "top_p": a.top_p}
    summary.update(C.summarize([r["scores"] for r in records]))
    summary.update(C.best_of_n(by_prompt))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # A few listenable examples: best and worst sample for the first prompts.
    from rewards import steps_to_midi
    midi_dir = out / "midi"
    midi_dir.mkdir(exist_ok=True)
    with open(midi_dir / "captions.txt", "w") as f:
        for i in range(min(a.save_midi, len(prompts))):
            rs = sorted((r for r in records if r["prompt"] == i), key=lambda r: r["scores"]["reward"])
            for tag, r in (("best", rs[-1]), ("worst", rs[0])):
                name = f"p{i:03d}_{tag}_r{r['scores']['reward']:.2f}.mid"
                steps_to_midi(r["steps"]).write(str(midi_dir / name))
                f.write(f"{name}\t{prompts[i].caption}\n")


if __name__ == "__main__":
    main()
