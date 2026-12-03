"""End-to-end smoke runs of rl_generate / rl_dpo / rl_grpo with a tiny fake model.

Real checkpoints and the sentence-transformer text tower are replaced by stubs,
so this exercises every line of the scripts' control flow on CPU in seconds.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rewards as R  # noqa: E402
import rl_common as C  # noqa: E402
import rl_dpo, rl_generate, rl_grpo  # noqa: E402,E401
import rl_policy as P  # noqa: E402
from test_rl_policy import tiny  # noqa: E402


class FakeProjector(torch.nn.Module):
    """Stand-in for PrefixProjector: (B, 16) text embedding -> (B, 8, 64) prefix."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.lin = torch.nn.Linear(16, 8 * 64)

    def forward(self, x):
        return self.lin(x).view(x.size(0), 8, 64) * 0.3


class FakeComponents(P.Components):
    def __init__(self):
        g = tiny(block=96)
        proj = FakeProjector().eval()
        for p in list(g.parameters()) + list(proj.parameters()):
            p.requires_grad_(False)
        super().__init__(clap=None, projector=proj, base_gpt=g)

    def text_emb(self, captions, device):
        return torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(hash(c) % 2**31))
                            for c in captions])

    @torch.no_grad()
    def prefix(self, captions, device):
        return self.projector(self.text_emb(captions, device))


PROMPTS = [C.Prompt(f"song {i}", R.Target(i % 12, bool(i % 2), frozenset({0, 16})), f"loc{i}") for i in range(40)]


def patch(monkeypatch):
    monkeypatch.setattr(P, "load_components", lambda *a, **k: FakeComponents())
    monkeypatch.setattr(C, "load_prompts", lambda src, split, n_eval, excl=None, seed=17:
                        PROMPTS[:8] if split == "eval" else PROMPTS[8:])
    monkeypatch.setattr(C, "RewardPool", lambda workers=0: _SerialPool())


class _SerialPool:
    def __call__(self, steps, targets):
        return [C._score_one(j) for j in zip(steps, targets)]

    def close(self):
        pass


class _RandomPool(_SerialPool):
    """A random tiny model scores 0 on everything, which gives zero advantages and
    so zero gradients. Random scores make the update path actually run."""

    def __call__(self, steps, targets):
        out = super().__call__(steps, targets)
        g = torch.Generator().manual_seed(len(steps))
        for s, k in zip(out, torch.rand(len(out), generator=g).tolist()):
            s.update(key=k, instruments=k, valid=1.0, reward=k)
        return out


def run(monkeypatch, mod, argv):
    monkeypatch.setattr(sys, "argv", ["x"] + argv)
    mod.main()


def test_generate_dpo_grpo_end_to_end(monkeypatch, tmp_path):
    patch(monkeypatch)
    gen = tmp_path / "gen"
    run(monkeypatch, rl_generate, ["--split", "train", "--n", "4", "--max-steps", "40", "--batch", "16",
                                   "--save-midi", "2", "--out", str(gen)])
    summ = json.loads((gen / "summary.json").read_text())
    assert summ["n_prompts"] == 32 and "best_of_4" in summ

    # Force some pairs to exist (random tiny model rarely makes valid music).
    data = torch.load(gen / "samples.pt", weights_only=False)
    for r in data["records"]:
        if r["sample"] == 0:
            r["scores"].update(reward=1.0, valid=1.0)
    torch.save(data, gen / "samples.pt")

    for loss in ("dpo", "ipo", "rdpo"):
        out = tmp_path / loss
        run(monkeypatch, rl_dpo, ["--data", str(gen / "samples.pt"), "--loss", loss, "--alpha", "0.01",
                                  "--batch", "4", "--epochs", "1", "--log-every", "1", "--max-steps", "40", "--out", str(out)])
        assert (out / "policy_final.pt").exists()
        lines = (out / "log.jsonl").read_text().strip().splitlines()
        assert any("loss" in json.loads(l) for l in lines)

    out = tmp_path / "grpo"
    run(monkeypatch, rl_grpo, ["--iters", "3", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "40",
                               "--eval-every", "2", "--save-every", "2", "--drop-flat-groups", "--out", str(out)])
    assert (out / "policy_final.pt").exists()

    # Evaluate the GRPO checkpoint (exercises the KL-to-base path).
    ev = tmp_path / "ev"
    run(monkeypatch, rl_generate, ["--split", "eval", "--n", "2", "--max-steps", "40",
                                   "--policy-ckpt", str(out / "policy_final.pt"), "--out", str(ev)])
    assert "kl_to_base" in json.loads((ev / "summary.json").read_text())
    assert "prefix_state_dict" not in torch.load(out / "policy_final.pt", weights_only=True)

    # Train the prefix projector too, continuing from the frozen-projector checkpoint.
    monkeypatch.setattr(C, "RewardPool", lambda workers=0: _RandomPool())
    pre = tmp_path / "grpo_prefix"
    run(monkeypatch, rl_grpo, ["--iters", "3", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "40",
                               "--eval-every", "2", "--save-every", "2", "--train-prefix", "--prefix-lr", "1e-3",
                               "--init-ckpt", str(out / "policy_final.pt"), "--out", str(pre)])
    ck = torch.load(pre / "policy_final.pt", weights_only=True)
    base_w = FakeComponents().projector.lin.weight
    assert not torch.equal(ck["prefix_state_dict"]["lin.weight"], base_w)      # the projector moved
    recs = [json.loads(l) for l in (pre / "log.jsonl").read_text().splitlines()]
    assert any(r.get("prefix_shift", 0) > 0 for r in recs)

    # A further run continues from it and keeps its projector; eval uses it.
    cont = tmp_path / "grpo_prefix_cont"
    run(monkeypatch, rl_grpo, ["--iters", "1", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "40",
                               "--init-ckpt", str(pre / "policy_final.pt"), "--out", str(cont)])
    ck2 = torch.load(cont / "policy_final.pt", weights_only=True)
    assert torch.equal(ck2["prefix_state_dict"]["lin.weight"], ck["prefix_state_dict"]["lin.weight"])
    ev2 = tmp_path / "ev_prefix"
    run(monkeypatch, rl_generate, ["--split", "eval", "--n", "2", "--max-steps", "40",
                                   "--policy-ckpt", str(pre / "policy_final.pt"), "--out", str(ev2)])
    assert "kl_to_base" in json.loads((ev2 / "summary.json").read_text())
