"""Offline preference optimisation (DPO / IPO / R-DPO) on verifier-ranked pairs.

Pairs come from rl_generate.py samples on the TRAIN split: for each prompt,
chosen = highest-reward valid sample, rejected = lowest-reward sample, kept
only if the reward gap >= --min-margin.

  python src/rl_dpo.py --data runs/dpo_data/samples.pt --loss dpo  --out runs/dpo
  python src/rl_dpo.py --data runs/dpo_data/samples.pt --loss ipo  --out runs/ipo
  python src/rl_dpo.py --data runs/dpo_data/samples.pt --loss rdpo --alpha 0.01 --out runs/rdpo

Losses (Delta = log-ratio policy/ref, w = chosen, l = rejected):
  dpo : -log sigma(beta * (Delta_w - Delta_l))                       Rafailov et al. 2023
  ipo : (Delta_w - Delta_l - 1/(2 beta))^2                           Azar et al. 2024
  rdpo: -log sigma(beta * (Delta_w - Delta_l) + alpha * (|y_w| - |y_l|))   Park et al. 2024
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import rl_common as C
import rl_policy as P
from compound import N_AXES, SENTINELS, STEP_PAD


def build_pairs(data, min_margin: float):
    prompts = data["prompts"]
    groups = {}
    for r in data["records"]:
        groups.setdefault(r["prompt"], []).append(r)
    pairs = []
    for i, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["scores"]["reward"])
        w, l = rs[-1], rs[0]
        if w["scores"]["valid"] < 1 or w["scores"]["reward"] - l["scores"]["reward"] < min_margin:
            continue
        pairs.append((prompts[i][0], w["steps"], l["steps"], w["scores"]["reward"], l["scores"]["reward"]))
    return pairs


def pad_steps(seqs, device):
    T = max(len(s) for s in seqs)
    pad = list(SENTINELS)
    pad[0] = STEP_PAD
    steps = torch.tensor([s + [pad] * (T - len(s)) for s in seqs], dtype=torch.long, device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], dtype=torch.bool, device=device)
    return steps, mask


def main():
    p = C.add_model_args(argparse.ArgumentParser())
    p.add_argument("--data", required=True)
    p.add_argument("--loss", choices=["dpo", "ipo", "rdpo"], default="dpo")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.0, help="R-DPO length coefficient")
    p.add_argument("--min-margin", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--batch", type=int, default=32, help="pairs per step")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    C.seed_all(a.seed)
    dev = C.pick_device()
    out = Path(a.out)
    log = C.JsonlLogger(out / "log.jsonl")
    comp = P.load_components(a.gpt_ckpt, a.clap_ckpt, a.prefix_ckpt, dev)
    pairs = build_pairs(torch.load(a.data, weights_only=False), a.min_margin)
    print(f"[dpo] {len(pairs)} pairs (min_margin={a.min_margin})")
    policy = comp.fresh_policy().eval()          # eval(): no dropout, exact log-ratios
    ref = comp.base_gpt
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.0)
    excl = C.locations_in_jsonl(a.exclude_jsonl) if a.exclude_jsonl else None
    eval_prompts = C.load_prompts(a.prompts, "eval", a.n_eval, excl)[:64]
    pool = C.RewardPool(a.reward_workers)

    def quick_eval(step):
        caps = [pr.caption for pr in eval_prompts for _ in range(4)]
        tg = [pr.target for pr in eval_prompts for _ in range(4)]
        ro = P.sample(policy, comp.prefix(caps, dev), a.max_steps)
        log.log(step=step, **C.summarize(pool(ro.step_lists(), tg), "eval_"),
                eval_length=float(ro.lengths.float().mean()))

    step = 0
    quick_eval(step)
    for epoch in range(a.epochs):
        random.shuffle(pairs)
        for s in range(0, len(pairs) - a.batch + 1, a.batch):
            b = pairs[s:s + a.batch]
            pre = comp.prefix([x[0] for x in b], dev)
            pre2 = torch.cat([pre, pre], 0)
            steps, mask = pad_steps([x[1] for x in b] + [x[2] for x in b], dev)
            with torch.no_grad():
                lr_ = P.sequence_logprob(ref, pre2, steps, mask).sum(-1)
            lp = P.sequence_logprob(policy, pre2, steps, mask).sum(-1)
            n = len(b)
            dw, dl = lp[:n] - lr_[:n], lp[n:] - lr_[n:]
            margin = dw - dl
            if a.loss == "dpo":
                loss = -F.logsigmoid(a.beta * margin).mean()
            elif a.loss == "ipo":
                loss = ((margin - 1.0 / (2 * a.beta)) ** 2).mean()
            else:
                lens = mask.sum(-1).float()
                loss = -F.logsigmoid(a.beta * margin + a.alpha * (lens[:n] - lens[n:])).mean()
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            step += 1
            if step % a.log_every == 0:
                lens = mask.sum(-1).float()
                # chosen/rejected logp both falling = likelihood displacement
                log.log(step=step, epoch=epoch, loss=loss.item(), grad_norm=float(gn),
                        pref_acc=float((margin > 0).float().mean()), margin=float(margin.mean()),
                        chosen_logratio=float(dw.mean()), rejected_logratio=float(dl.mean()),
                        chosen_len=float(lens[:n].mean()), rejected_len=float(lens[n:].mean()))
            if step % a.eval_every == 0:
                quick_eval(step)
        torch.save({"policy_state_dict": policy.state_dict(), "args": vars(a), "step": step},
                   out / f"policy_epoch{epoch}.pt")
    quick_eval(step)
    torch.save({"policy_state_dict": policy.state_dict(), "args": vars(a), "step": step}, out / "policy_final.pt")
    pool.close()


if __name__ == "__main__":
    main()
