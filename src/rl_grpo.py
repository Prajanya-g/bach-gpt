"""GRPO with verifiable rewards on the text-conditioned CompoundGPT.

Per iteration: P prompts x G samples from the current policy (temperature 1,
no truncation, so recorded log-probs are exact), score with the verifier,
group-relative advantages, then clipped-surrogate updates + KL to the base.

  python src/rl_grpo.py --out runs/grpo                        # GRPO (Shao et al.)
  python src/rl_grpo.py --adv-norm none --agg token --clip-high 0.28 --out runs/grpo_dapo
                                                               # Dr.GRPO / DAPO-style variants

Options map onto the class readings:
  --adv-norm std|none     std-normalised advantages (GRPO) vs mean-only (Dr. GRPO)
  --agg seq|token         per-sequence mean (GRPO) vs token-level mean (DAPO)
  --clip-high             asymmetric "clip-higher" upper bound (DAPO)
  --drop-flat-groups      skip groups whose rewards are all equal (DAPO dynamic sampling)
  --kl-beta               k3 KL penalty to the base model per step
  --train-prefix          also train the prefix projector (caption -> 8 conditioning
                          tokens); the KL reference stays base GPT + base projector
  --init-ckpt             continue from an RL checkpoint instead of the base model
"""

from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass
from pathlib import Path

import torch

import rl_common as C
import rl_policy as P


@dataclass
class GRPOConfig:
    clip_low: float = 0.2
    clip_high: float = 0.2
    kl_beta: float = 0.02
    agg: str = "token"            # "token" | "seq"
    minibatches: int = 2
    epochs: int = 1
    max_grad_norm: float = 1.0


def group_advantages(rewards: torch.Tensor, G: int, norm: str = "std", eps: float = 1e-6):
    """rewards: (P*G,) laid out prompt-major. Returns (adv, keep) where keep drops flat groups."""
    r = rewards.view(-1, G)
    adv = r - r.mean(1, keepdim=True)
    if norm == "std":
        adv = adv / (r.std(1, keepdim=True) + eps)
    flat = (r.max(1).values - r.min(1).values) < 1e-9
    keep = (~flat).unsqueeze(1).expand_as(r)
    return adv.reshape(-1), keep.reshape(-1)


def grpo_update(policy, ref, opt, prefix, ro: P.Rollout, adv: torch.Tensor,
                cfg: GRPOConfig, prefix_fn=None, ref_prefix=None, params=None) -> dict:
    """One GRPO update on a batch of rollouts. adv: (B,) per-sequence advantages.

    prefix     : (B, K, d) prefixes the rollouts were sampled with.
    prefix_fn  : optional idx -> (b, K, d) prefixes WITH grad, for a trainable
                 projector; defaults to prefix[idx] (frozen projector).
    ref_prefix : prefixes for the frozen reference model; defaults to prefix.
    params     : parameters to gradient-clip; defaults to the policy's.
    """
    B = ro.steps.size(0)
    params = list(policy.parameters()) if params is None else params
    with torch.no_grad():
        ref_lp = P.sequence_logprob(ref, prefix if ref_prefix is None else ref_prefix, ro.steps, ro.mask)
    old_lp = ro.logp
    stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "ratio_max": 0.0}
    n_updates = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(B, device=ro.steps.device)
        for idx in perm.chunk(cfg.minibatches):
            m = ro.mask[idx].float()
            pre_mb = prefix[idx] if prefix_fn is None else prefix_fn(idx)
            new_lp = P.sequence_logprob(policy, pre_mb, ro.steps[idx], ro.mask[idx])
            ratio = torch.exp(new_lp - old_lp[idx])
            A = adv[idx].unsqueeze(1)
            surr = torch.minimum(ratio * A, ratio.clamp(1 - cfg.clip_low, 1 + cfg.clip_high) * A)
            d = ref_lp[idx] - new_lp
            kl = torch.exp(d) - d - 1                         # k3 estimator, >= 0
            per_step = -(surr - cfg.kl_beta * kl) * m
            if cfg.agg == "token":
                loss = per_step.sum() / m.sum().clamp(min=1)
            else:
                loss = (per_step.sum(1) / m.sum(1).clamp(min=1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                clipped = ((ratio < 1 - cfg.clip_low) | (ratio > 1 + cfg.clip_high)).float()
                stats["loss"] += loss.item()
                stats["kl"] += float((kl * m).sum() / m.sum().clamp(min=1))
                stats["clip_frac"] += float((clipped * m).sum() / m.sum().clamp(min=1))
                stats["ratio_max"] = max(stats["ratio_max"], float((ratio * m).max()))
            n_updates += 1
    for k in ("loss", "kl", "clip_frac"):
        stats[k] /= max(n_updates, 1)
    return stats


def main():
    p = C.add_model_args(argparse.ArgumentParser())
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--prompts-per-iter", type=int, default=32)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=None)
    p.add_argument("--adv-norm", choices=["std", "none"], default="std")
    p.add_argument("--agg", choices=["token", "seq"], default="token")
    p.add_argument("--minibatches", type=int, default=2)
    p.add_argument("--drop-flat-groups", action="store_true")
    p.add_argument("--reward-mode", choices=C.REWARD_MODES, default="full",
                   help="no_gate = remove the validity gate (reward-hacking ablation)")
    p.add_argument("--train-prefix", action="store_true",
                   help="also train the prefix projector (the caption -> conditioning tokens layer)")
    p.add_argument("--prefix-lr", type=float, default=None, help="projector lr; default = --lr")
    p.add_argument("--init-ckpt", default=None,
                   help="continue from an RL checkpoint (the KL reference stays the base model)")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    C.seed_all(a.seed)
    dev = C.pick_device()
    out = Path(a.out)
    log = C.JsonlLogger(out / "log.jsonl")
    comp = P.load_components(a.gpt_ckpt, a.clap_ckpt, a.prefix_ckpt, dev)
    excl = C.locations_in_jsonl(a.exclude_jsonl) if a.exclude_jsonl else None
    train = C.load_prompts(a.prompts, "train", a.n_eval, excl)
    eval_prompts = C.load_prompts(a.prompts, "eval", a.n_eval, excl)[:64]
    print(f"[grpo] train prompts={len(train)}")
    policy = comp.fresh_policy().eval()           # eval(): dropout off -> exact ratios
    ref = comp.base_gpt
    proj = copy.deepcopy(comp.projector).eval()   # the policy's projector; comp.projector stays the reference
    prefix_trained = False
    if a.init_ckpt:
        prefix_trained = P.load_policy_state(policy, a.init_ckpt, dev, proj)
        print(f"[grpo] continuing from {a.init_ckpt} (trained projector in checkpoint: {prefix_trained})")
    groups = [{"params": list(policy.parameters()), "lr": a.lr}]
    if a.train_prefix:
        prefix_trained = True
        for q in proj.parameters():
            q.requires_grad_(True)
        groups.append({"params": list(proj.parameters()), "lr": a.prefix_lr or a.lr})
    params = [q for grp in groups for q in grp["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    cfg = GRPOConfig(clip_low=a.clip, clip_high=a.clip_high or a.clip, kl_beta=a.kl_beta,
                     agg=a.agg, minibatches=a.minibatches)
    pool = C.RewardPool(a.reward_workers)
    rng = random.Random(a.seed)

    def quick_eval(it):
        caps = [pr.caption for pr in eval_prompts for _ in range(4)]
        tg = [pr.target for pr in eval_prompts for _ in range(4)]
        with torch.no_grad():
            pre = proj(comp.text_emb(caps, dev))
        ro = P.sample(policy, pre, a.max_steps)
        log.log(iter=it, **C.summarize(pool(ro.step_lists(), tg), "eval_"),
                eval_length=float(ro.lengths.float().mean()))

    def save(name, it):
        ck = {"policy_state_dict": policy.state_dict(), "args": vars(a), "iter": it}
        if prefix_trained:
            ck["prefix_state_dict"] = proj.state_dict()
        torch.save(ck, out / name)

    quick_eval(0)
    for it in range(1, a.iters + 1):
        batch = rng.sample(train, a.prompts_per_iter)
        caps = [pr.caption for pr in batch for _ in range(a.group)]
        tgts = [pr.target for pr in batch for _ in range(a.group)]
        temb = comp.text_emb(caps, dev)             # frozen CLAP text embedding, no grad
        with torch.no_grad():
            pre = proj(temb)                        # what the policy is conditioned on
            ref_pre = comp.projector(temb)          # what the base model is conditioned on
        ro = P.sample(policy, pre, a.max_steps)
        scores = pool(ro.step_lists(), tgts)
        r = torch.tensor([C.combine(s, a.reward_mode) for s in scores], device=dev)
        adv, keep = group_advantages(r, a.group, a.adv_norm)
        if a.drop_flat_groups and not keep.any():
            st = {"skipped": 1}                    # nothing to learn from; still eval/save below
        else:
            if a.drop_flat_groups:
                idx = keep.nonzero().squeeze(1)
                pre_u, ref_u, temb_u, adv_u = pre[idx], ref_pre[idx], temb[idx], adv[idx]
                ro_u = P.Rollout(ro.steps[idx], ro.mask[idx], ro.logp[idx])
            else:
                pre_u, ref_u, temb_u, adv_u, ro_u = pre, ref_pre, temb, adv, ro
            prefix_fn = (lambda i: proj(temb_u[i])) if a.train_prefix else None
            st = grpo_update(policy, ref, opt, pre_u, ro_u, adv_u, cfg,
                             prefix_fn=prefix_fn, ref_prefix=ref_u, params=params)
            if prefix_trained:                     # how far the conditioning has moved from the base
                st["prefix_shift"] = float((pre - ref_pre).norm() / ref_pre.norm().clamp(min=1e-8))
        s = C.summarize(scores)
        log.log(iter=it, **s, train_reward=float(r.mean()), length=float(ro.lengths.float().mean()),
                entropy_proxy=float(-(ro.logp.sum() / ro.mask.sum())),
                frac_flat_groups=float(1 - keep.float().mean()), **st)
        if it % a.eval_every == 0:
            quick_eval(it)
        if it % a.save_every == 0 or it == a.iters:
            save(f"policy_iter{it}.pt" if it != a.iters else "policy_final.pt", it)
    pool.close()


if __name__ == "__main__":
    main()
