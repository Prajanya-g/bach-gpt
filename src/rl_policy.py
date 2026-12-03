"""Policy utilities for RL on the text-conditioned CompoundGPT.

Action factorisation
--------------------
One action = one compound step. The 7 heads are conditionally independent
given the hidden state, and for each step type only some axes carry
information (see compound.py docstring). We therefore define the action as
the *canonical* step: the sampled step type plus the sampled values of the
axes that apply to that type, with every non-applicable axis set to its
sentinel. Its exact log-probability is

    log pi(step) = log p(type) + sum_{a active for type} log p_a(value_a)

(the inactive heads marginalise to 1). The sampler feeds the canonical step
back as the next input, so rollouts stay on the training distribution
(training data always has sentinels in inactive axes).

Post-processing (truncate to last bar boundary, drop pitch bends, decode) is
a deterministic function of the full trajectory, so it is part of the reward,
not the policy: no step needs to be masked out of the policy gradient.

Sequence layout (identical to generate_conditional_compound.py):
    [prefix_0 .. prefix_{K-1}, BOS, s_0, s_1, ...], positions 0..K+T
logits at position K+t predict s_t.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from compound import (
    AXIS_SIZES, N_AXES, SENTINELS, STEP_BAR_END, STEP_BAR_START, STEP_BOS,
    STEP_CC, STEP_CHORD_END, STEP_CHORD_START, STEP_EOS, STEP_NOTE, STEP_PAD,
    STEP_PB, STEP_PEDAL_DOWN, STEP_PEDAL_UP, N_STEP_TYPES,
)

# axis order: step, pitch, dur, vel, pos, voice, aux
_ACTIVE_ROWS = {
    STEP_PAD:         (1, 0, 0, 0, 0, 0, 0),
    STEP_BOS:         (1, 0, 0, 0, 0, 0, 0),
    STEP_EOS:         (1, 0, 0, 0, 0, 0, 0),
    STEP_BAR_START:   (1, 0, 0, 0, 1, 1, 0),
    STEP_BAR_END:     (1, 0, 0, 0, 0, 1, 0),
    STEP_NOTE:        (1, 1, 1, 1, 1, 1, 1),
    STEP_PEDAL_DOWN:  (1, 0, 0, 0, 1, 1, 1),
    STEP_PEDAL_UP:    (1, 0, 0, 0, 1, 1, 1),
    STEP_CC:          (1, 0, 0, 0, 1, 1, 1),
    STEP_PB:          (1, 0, 0, 0, 1, 1, 1),
    STEP_CHORD_START: (1, 0, 0, 0, 1, 1, 0),
    STEP_CHORD_END:   (1, 0, 0, 0, 1, 1, 0),
}
ACTIVE = torch.tensor([_ACTIVE_ROWS[t] for t in range(N_STEP_TYPES)], dtype=torch.bool)
SENT = torch.tensor(SENTINELS, dtype=torch.long)
TERMINAL_TYPES = (STEP_EOS, STEP_PAD)


def active_mask(step_types: torch.Tensor) -> torch.Tensor:
    """(...,) step-type ids -> (..., N_AXES) bool mask of axes that apply."""
    return ACTIVE.to(step_types.device)[step_types]


def canonicalize(steps: torch.Tensor) -> torch.Tensor:
    """Set non-applicable axes to their sentinels. steps: (..., N_AXES)."""
    m = active_mask(steps[..., 0])
    return torch.where(m, steps, SENT.to(steps.device).expand_as(steps))


# --- Model plumbing ------------------------------------------------------------

def step_embeds(gpt, steps: torch.Tensor) -> torch.Tensor:
    """(B, T, N_AXES) -> (B, T, d_model), same as the model's own input path."""
    x = gpt.input_embeds[0](steps[..., 0])
    for a in range(1, gpt.n_axes):
        x = x + gpt.input_embeds[a](steps[..., a])
    return x


def forward_cached(gpt, x: torch.Tensor, start_pos: int,
                   past: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None):
    """Incremental forward over embeddings x: (B, Tq, d). Returns (logits list, present)."""
    B, Tq, _ = x.shape
    pos = torch.arange(start_pos, start_pos + Tq, device=x.device).unsqueeze(0)
    h = gpt.drop(x + gpt.wpe(pos))
    present = []
    for i, block in enumerate(gpt.blocks):
        h, _, kv = block(h, use_cache=True, past_kv=None if past is None else past[i])
        present.append(kv)
    h = gpt.ln_f(h)
    return [head(h) for head in gpt.heads], present


def forward_full(gpt, x: torch.Tensor) -> List[torch.Tensor]:
    pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
    return gpt(inputs_embeds=x, position_ids=pos)


def bos_steps(B: int, device) -> torch.Tensor:
    s = SENT.clone()
    s[0] = STEP_BOS
    return s.to(device).view(1, 1, N_AXES).expand(B, 1, N_AXES)


def _process_logits(l: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Batched temperature / top-k / top-p on (B, V) logits."""
    l = l / temperature
    if top_k > 0 and top_k < l.size(-1):
        kth = torch.topk(l, top_k, dim=-1).values[..., -1:]
        l = l.masked_fill(l < kth, float("-inf"))
    if top_p < 1.0:
        sl, si = torch.sort(l, descending=True, dim=-1)
        cp = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
        remove = cp > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sl = sl.masked_fill(remove, float("-inf"))
        l = torch.full_like(l, float("-inf")).scatter(-1, si, sl)
    return l


@dataclass
class Rollout:
    steps: torch.Tensor      # (B, T, N_AXES) canonical steps (BOS excluded)
    mask: torch.Tensor       # (B, T) True for real actions (incl. the terminal EOS)
    logp: torch.Tensor       # (B, T) log-prob of each action under the SAMPLING distribution

    @property
    def lengths(self) -> torch.Tensor:
        return self.mask.sum(-1)

    def step_lists(self) -> List[List[List[int]]]:
        out = []
        for b in range(self.steps.size(0)):
            n = int(self.mask[b].sum())
            out.append(self.steps[b, :n].tolist())
        return out


@torch.no_grad()
def sample(gpt, prefix: torch.Tensor, max_steps: int, temperature: float = 1.0,
           top_k: int = 0, top_p: float = 1.0) -> Rollout:
    """Batched KV-cached sampling. prefix: (B, K, d_model) soft prompt embeddings.

    With temperature=1, top_k=0, top_p=1 the recorded logp is exactly the
    policy's log-prob (needed for importance ratios in GRPO).
    """
    B, K, _ = prefix.shape
    device = prefix.device
    max_steps = min(max_steps, gpt.config.block_size - K - 1)
    x = torch.cat([prefix, step_embeds(gpt, bos_steps(B, device))], dim=1)
    logits, past = forward_cached(gpt, x, 0)
    cur = K + 1
    done = torch.zeros(B, dtype=torch.bool, device=device)
    sent = SENT.to(device)
    pad_step = sent.clone()
    pad_step[0] = STEP_PAD
    all_steps, all_mask, all_logp = [], [], []
    truncated = temperature != 1.0 or top_k > 0 or top_p < 1.0
    for _ in range(max_steps):
        chosen, lps = [], []
        for a in range(N_AXES):
            la = logits[a][:, -1, :].float()
            if truncated and la.device.type == "mps":
                # The truncation ops (topk / sort / cumsum / scatter) made memory
                # balloon on a Mac when run on MPS (cause not isolated). These
                # tensors are tiny (B x vocab), so truncate and sample on the CPU.
                la = la.cpu()
            la = _process_logits(la, temperature, top_k, top_p)
            logprobs = F.log_softmax(la, dim=-1)
            v = torch.multinomial(logprobs.exp(), 1).squeeze(-1)
            chosen.append(v.to(device))
            lps.append(logprobs.gather(-1, v.unsqueeze(-1)).squeeze(-1).to(device))
        step = torch.stack(chosen, -1)                       # (B, N_AXES)
        act = active_mask(step[:, 0])
        step = torch.where(act, step, sent.expand_as(step))
        lp = (torch.stack(lps, -1) * act).sum(-1)
        alive = ~done
        step = torch.where(alive.unsqueeze(-1), step, pad_step.expand_as(step))
        all_steps.append(step)
        all_mask.append(alive)
        all_logp.append(torch.where(alive, lp, torch.zeros_like(lp)))
        done = done | (alive & ((step[:, 0] == STEP_EOS) | (step[:, 0] == STEP_PAD)))
        if bool(done.all()):
            break
        logits, past = forward_cached(gpt, step_embeds(gpt, step.unsqueeze(1)), cur, past)
        cur += 1
    return Rollout(torch.stack(all_steps, 1), torch.stack(all_mask, 1), torch.stack(all_logp, 1))


def sequence_logprob(gpt, prefix: torch.Tensor, steps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Teacher-forced per-step log-prob of canonical steps. Differentiable.

    prefix: (B, K, d); steps: (B, T, N_AXES); mask: (B, T). Returns (B, T),
    zero where mask is False.
    """
    B, T, _ = steps.shape
    K = prefix.size(1)
    inp = torch.cat([bos_steps(B, steps.device), steps[:, :-1]], dim=1)
    x = torch.cat([prefix, step_embeds(gpt, inp)], dim=1)
    logits = forward_full(gpt, x)
    act = active_mask(steps[..., 0])
    total = torch.zeros(B, T, device=steps.device)
    for a in range(N_AXES):
        lp = F.log_softmax(logits[a][:, K:K + T, :].float(), dim=-1)
        total = total + lp.gather(-1, steps[..., a:a + 1]).squeeze(-1) * act[..., a]
    return total * mask


# --- Loading -------------------------------------------------------------------

@dataclass
class Components:
    clap: torch.nn.Module            # frozen; owns the ORIGINAL gpt (do not train it)
    projector: torch.nn.Module       # frozen prefix projector
    base_gpt: torch.nn.Module        # the gpt as loaded (shared with clap)

    @torch.no_grad()
    def text_emb(self, captions: List[str], device) -> torch.Tensor:
        from prefix_projector import clap_text_for_prefix_projector
        return clap_text_for_prefix_projector(self.clap, captions, device=device)

    @torch.no_grad()
    def prefix(self, captions: List[str], device) -> torch.Tensor:
        return self.projector(self.text_emb(captions, device))

    def fresh_policy(self) -> torch.nn.Module:
        """Independent copy of the generator for training / as frozen reference."""
        g = copy.deepcopy(self.base_gpt)
        for p in g.parameters():
            p.requires_grad_(True)
        return g


def load_components(gpt_ckpt: str, clap_ckpt: str, prefix_ckpt: str, device,
                    n_prefix_tokens: int = 8) -> Components:
    """Reproduce the Phase-3 load exactly (as generate_conditional_compound.py)."""
    from prefix_projector import load_phase3_compound_components
    clap, gpt, projector, _ = load_phase3_compound_components(
        compound_midi_checkpoint=gpt_ckpt, compound_clap_checkpoint=clap_ckpt,
        n_prefix_tokens=n_prefix_tokens, device=device)
    ck = torch.load(Path(prefix_ckpt), map_location=device, weights_only=True)
    state = None
    if isinstance(ck, dict):
        state = ck.get("projector_state_dict") or ck.get("model_state_dict") or ck.get("model")
    missing, unexpected = projector.load_state_dict(state if state is not None else ck, strict=False)
    if missing:
        raise RuntimeError(f"prefix projector checkpoint missing keys: {missing}")
    for m in (clap, gpt, projector):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return Components(clap, projector, gpt)


def load_policy_state(gpt, path: str, device, projector=None) -> bool:
    """Load an RL checkpoint into gpt. If the checkpoint carries a trained prefix
    projector and `projector` is given, load that too (in place).
    Returns True when a trained projector was loaded."""
    ck = torch.load(path, map_location=device, weights_only=True)
    gpt.load_state_dict(ck["policy_state_dict"] if "policy_state_dict" in ck else ck)
    if projector is not None and isinstance(ck, dict) and "prefix_state_dict" in ck:
        projector.load_state_dict(ck["prefix_state_dict"])
        return True
    return False
