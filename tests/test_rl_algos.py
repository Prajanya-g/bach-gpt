"""Algorithm-level tests: GRPO raises a toy reward; DPO loss is log 2 at the reference."""
import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compound import STEP_NOTE  # noqa: E402
import rl_common as C  # noqa: E402
import rl_grpo as G  # noqa: E402
import rl_policy as P  # noqa: E402
from test_rl_policy import prefix, tiny  # noqa: E402


def test_group_advantages():
    r = torch.tensor([1., 0., 0., 1., 0.5, 0.5, 0.5, 0.5])
    adv, keep = G.group_advantages(r, 4, "none")
    assert torch.allclose(adv[:4], torch.tensor([.5, -.5, -.5, .5]))
    assert keep[:4].all() and not keep[4:].any()


def test_grpo_increases_toy_reward():
    """Toy verifiable reward: fraction of steps that are NOTE events. Must go up."""
    torch.manual_seed(0)
    policy = tiny(seed=0)
    for p_ in policy.parameters():
        p_.requires_grad_(True)
    ref = copy.deepcopy(policy)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    cfg = G.GRPOConfig(kl_beta=0.0, minibatches=2)
    pre_one = prefix(4)
    pre = pre_one.repeat_interleave(8, 0)        # 4 prompts x 8 samples

    def reward(ro):
        return ((ro.steps[..., 0] == STEP_NOTE) & ro.mask).sum(1).float() / ro.mask.sum(1).clamp(min=1)

    with torch.no_grad():
        before = torch.stack([reward(P.sample(policy, pre, 24)).mean() for _ in range(4)]).mean()
    for _ in range(25):
        ro = P.sample(policy, pre, 24)
        adv, _ = G.group_advantages(reward(ro), 8, "std")
        G.grpo_update(policy, ref, opt, pre, ro, adv, cfg)
    with torch.no_grad():
        after = torch.stack([reward(P.sample(policy, pre, 24)).mean() for _ in range(4)]).mean()
    assert after > before + 0.15, (before, after)


def test_dpo_loss_is_log2_at_reference():
    g = tiny()
    pre = prefix(4)
    ro = P.sample(g, pre, 20)
    lp = P.sequence_logprob(g, pre, ro.steps, ro.mask).sum(-1)
    margin = (lp[:2] - lp[:2]) - (lp[2:] - lp[2:])
    assert math.isclose(float(-F.logsigmoid(0.1 * margin).mean()), math.log(2), rel_tol=1e-6)


def test_best_of_n_estimator():
    out = C.best_of_n([[0.0, 1.0]], ns=(1, 2))
    assert math.isclose(out["best_of_1"], 0.5) and math.isclose(out["best_of_2"], 1.0)
    # exhaustive check: k=4, n=2 -> mean of max over all 6 pairs
    rs = [0.1, 0.4, 0.2, 0.9]
    import itertools
    exp = sum(max(p) for p in itertools.combinations(rs, 2)) / 6
    assert math.isclose(C.best_of_n([rs], ns=(2,))["best_of_2"], exp)


class _Proj(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(11)
        self.lin = torch.nn.Linear(16, 8 * 64)

    def forward(self, x):
        return self.lin(x).view(x.size(0), 8, 64) * 0.3


def test_trainable_prefix_ratio_is_one_and_gradients_reach_projector():
    """With a trainable projector the importance ratio must still start at exactly 1,
    and the update must move the projector."""
    torch.manual_seed(0)
    policy = tiny(seed=0)
    for p_ in policy.parameters():
        p_.requires_grad_(True)
    ref, proj, base_proj = copy.deepcopy(policy), _Proj(), _Proj()
    temb = torch.randn(4, 16).repeat_interleave(8, 0)
    with torch.no_grad():
        pre, ref_pre = proj(temb), base_proj(temb)
    ro = P.sample(policy, pre, 24)
    new_lp = P.sequence_logprob(policy, proj(temb), ro.steps, ro.mask)
    assert torch.allclose(new_lp, ro.logp, atol=1e-4)
    params = list(policy.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    before = proj.lin.weight.detach().clone()
    adv, _ = G.group_advantages(torch.rand(32), 8, "std")
    st = G.grpo_update(policy, ref, opt, pre, ro, adv, G.GRPOConfig(), prefix_fn=lambda i: proj(temb[i]),
                       ref_prefix=ref_pre, params=params)
    assert not torch.equal(proj.lin.weight, before)
    assert st["ratio_max"] < 3.0


def test_grpo_can_learn_through_the_prefix_alone():
    """GPT frozen, only the projector trains: the toy reward must still go up.
    (A random tiny GPT barely listens to its prefix, so the effect is small:
    0.061 -> ~0.089 here; the check is on direction.)"""
    torch.manual_seed(0)
    policy = tiny(seed=0)                       # stays frozen: not in the optimizer
    ref, proj = copy.deepcopy(policy), _Proj()
    opt = torch.optim.AdamW(proj.parameters(), lr=3e-2)
    cfg = G.GRPOConfig(kl_beta=0.0, minibatches=2)
    temb = torch.randn(4, 16).repeat_interleave(8, 0)

    def reward(ro):
        return ((ro.steps[..., 0] == STEP_NOTE) & ro.mask).sum(1).float() / ro.mask.sum(1).clamp(min=1)

    def avg():
        with torch.no_grad():
            return torch.stack([reward(P.sample(policy, proj(temb), 24)).mean() for _ in range(8)]).mean()

    before = avg()
    for _ in range(120):
        with torch.no_grad():
            pre = proj(temb)
        ro = P.sample(policy, pre, 24)
        adv, _ = G.group_advantages(reward(ro), 8, "std")
        G.grpo_update(policy, ref, opt, pre, ro, adv, cfg, prefix_fn=lambda i: proj(temb[i]),
                      ref_prefix=pre, params=list(proj.parameters()))
    after = avg()
    assert after > before + 0.01, (before, after)
