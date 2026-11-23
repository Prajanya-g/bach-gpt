"""Correctness tests for the RL policy plumbing, on a tiny random CompoundGPT."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compound import AXIS_SIZES, N_AXES, SENTINELS, STEP_EOS, STEP_NOTE, STEP_PAD  # noqa: E402
from compound_model import CompoundGPT, CompoundGPTConfig  # noqa: E402
import rl_policy as P  # noqa: E402


def tiny(seed=0, block=96):
    torch.manual_seed(seed)
    g = CompoundGPT(CompoundGPTConfig(block_size=block, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0))
    g.eval()
    return g


def prefix(B, K=8, d=64, seed=1):
    torch.manual_seed(seed)
    return torch.randn(B, K, d) * 0.5


def test_cached_forward_matches_full_forward():
    g = tiny()
    x = torch.randn(2, 20, 64)
    full = P.forward_full(g, x)
    l1, past = P.forward_cached(g, x[:, :12], 0)
    l2, _ = P.forward_cached(g, x[:, 12:], 12, past)
    for a in range(N_AXES):
        cached = torch.cat([l1[a], l2[a]], dim=1)
        assert torch.allclose(cached, full[a], atol=1e-5)


def test_sampler_logp_equals_teacher_forced_logp():
    """THE critical GRPO invariant: importance ratio is exactly 1 at the old policy."""
    g = tiny()
    pre = prefix(6)
    torch.manual_seed(3)
    ro = P.sample(g, pre, max_steps=60)
    tf = P.sequence_logprob(g, pre, ro.steps, ro.mask)
    assert ro.mask.any()
    assert torch.allclose(tf, ro.logp, atol=1e-4), (tf - ro.logp).abs().max()


def test_rollouts_are_canonical_and_terminate_cleanly():
    g = tiny()
    torch.manual_seed(4)
    ro = P.sample(g, prefix(8), max_steps=60)
    assert torch.equal(P.canonicalize(ro.steps), ro.steps)
    for b in range(ro.steps.size(0)):
        n = int(ro.mask[b].sum())
        assert ro.mask[b, :n].all() and not ro.mask[b, n:].any()        # contiguous prefix
        types = ro.steps[b, :n, 0]
        assert not ((types == STEP_EOS) | (types == STEP_PAD))[:-1].any()  # terminal only at end
        assert (ro.steps[b, n:, 0] == STEP_PAD).all()


def test_logprob_sums_only_active_axes():
    g = tiny()
    pre = prefix(1)
    s = torch.tensor(SENTINELS).clone()
    s[0] = STEP_EOS                                   # EOS: only the step axis is active
    steps = s.view(1, 1, N_AXES)
    lp = P.sequence_logprob(g, pre, steps, torch.ones(1, 1, dtype=torch.bool))
    x = torch.cat([pre, P.step_embeds(g, P.bos_steps(1, "cpu"))], 1)
    logits = P.forward_full(g, x)
    expected = torch.log_softmax(logits[0][0, -1], -1)[STEP_EOS]
    assert torch.allclose(lp[0, 0], expected, atol=1e-5)


def test_sequence_logprob_has_gradients():
    g = tiny()
    for p in g.parameters():
        p.requires_grad_(True)
    torch.manual_seed(5)
    ro = P.sample(g, prefix(2), max_steps=20)
    lp = P.sequence_logprob(g, prefix(2), ro.steps, ro.mask)
    lp.sum().backward()
    assert g.heads[0].weight.grad is not None and g.heads[0].weight.grad.abs().sum() > 0
