"""Verifiable rewards for text-to-MIDI RL (RLVR) on MidiCaps.

The compound tokenizer drops tempo / meter / key tokens and decode_compound
writes every piece at 4/4, 120 BPM, so tempo and time signature are NOT
controllable by the policy and are not rewarded. What the policy does control:

  * key + mode   -> estimated from a duration-weighted pitch-class histogram
                    with the Aarden-Essen profiles (music21's default, which
                    is what MidiCaps-style key labels come from)
  * instruments  -> 16 GM families (program // 8) + drums, compared with the
                    families of the instruments named in the caption
  * validity     -> multiplicative gate that zeroes degenerate outputs
                    (too few notes, too short, one repeated pitch, ...)

reward = validity * (W_KEY * key_score + W_INST * inst_score)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional, Sequence

import numpy as np
import pretty_midi

DRUMS = 16  # family index used for drums (matches tokenizer.DRUM_VOICE)
FAMILY_NAMES = [
    "piano", "chromatic_percussion", "organ", "guitar", "bass", "strings",
    "ensemble", "brass", "reed", "pipe", "synth_lead", "synth_pad",
    "synth_effects", "ethnic", "percussive", "sound_effects", "drums",
]

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
               "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}

# Aarden-Essen key profiles (music21 analyze('key') default). 98% exact
# agreement with music21 on 120 Bach chorales (Krumhansl-Kessler gave 79%).
_MAJOR = np.array([17.7661, 0.145624, 14.9265, 0.160186, 19.8049, 11.3587,
                   0.291248, 22.062, 0.145624, 8.15494, 0.232998, 4.95122])
_MINOR = np.array([18.2648, 0.737619, 14.0499, 16.8599, 0.702494, 14.4362,
                   0.702494, 18.6161, 4.56621, 1.93186, 7.37619, 1.75623])

W_KEY = 0.5
W_INST = 0.5


# --- Targets -----------------------------------------------------------------

@dataclass(frozen=True)
class Target:
    tonic: Optional[int]               # 0..11, None if caption has no key
    minor: Optional[bool]
    families: FrozenSet[int] = field(default_factory=frozenset)  # incl. DRUMS


def parse_key(key: str) -> tuple[Optional[int], Optional[bool]]:
    """'F# minor' / 'Eb major' -> (tonic pitch class, is_minor)."""
    if not key:
        return None, None
    parts = key.strip().split()
    if len(parts) != 2 or parts[1].lower() not in ("major", "minor"):
        return None, None
    name = _ENHARMONIC.get(parts[0], parts[0])
    if name not in PITCH_CLASSES:
        return None, None
    return PITCH_CLASSES.index(name), parts[1].lower() == "minor"


def program_family(program: int) -> int:
    """GM program 0..127 -> family 0..15; MidiCaps uses 128 for drums."""
    return DRUMS if program >= 128 else int(program) // 8


def target_from_row(row: Dict) -> Target:
    """Build the verifiable target from a MidiCaps row.

    instrument_numbers_sorted is in the same order as instrument_summary,
    which is truncated to the instruments the caption names, so we keep
    only that prefix.
    """
    tonic, minor = parse_key(row.get("key", "") or "")
    named = row.get("instrument_summary") or []
    progs = (row.get("instrument_numbers_sorted") or [])[: len(named)]
    return Target(tonic, minor, frozenset(program_family(p) for p in progs))


# --- Analysis of a generated piece -------------------------------------------

@dataclass
class Analysis:
    n_notes: int
    duration_s: float
    tonic: Optional[int]
    minor: Optional[bool]
    key_confidence: float              # correlation of the winning key profile
    families: FrozenSet[int]
    pc_entropy: float                  # bits, 0..log2(12)
    top_pitch_share: float             # share of notes on the most common pitch
    n_distinct_pitches: int


def estimate_key(pm: pretty_midi.PrettyMIDI) -> tuple[Optional[int], Optional[bool], float]:
    """Aarden-Essen profile correlation on a duration-weighted pitch-class histogram."""
    hist = np.zeros(12)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            hist[n.pitch % 12] += max(n.end - n.start, 1e-3)
    if hist.sum() == 0 or np.count_nonzero(hist) < 2:
        return None, None, 0.0
    best = (-2.0, None, None)
    for tonic in range(12):
        for minor, prof in ((False, _MAJOR), (True, _MINOR)):
            r = np.corrcoef(hist, np.roll(prof, tonic))[0, 1]
            if not np.isnan(r) and r > best[0]:
                best = (r, tonic, minor)
    return best[1], best[2], float(best[0])


def analyze(pm: pretty_midi.PrettyMIDI, min_family_notes: int = 4) -> Analysis:
    pitched = [n for i in pm.instruments if not i.is_drum for n in i.notes]
    all_notes = [n for i in pm.instruments for n in i.notes]
    fam_counts: Dict[int, int] = {}
    for inst in pm.instruments:
        f = DRUMS if inst.is_drum else program_family(inst.program)
        fam_counts[f] = fam_counts.get(f, 0) + len(inst.notes)
    families = frozenset(f for f, c in fam_counts.items() if c >= min_family_notes)

    pcs = np.bincount([n.pitch % 12 for n in pitched], minlength=12).astype(float)
    if pcs.sum():
        p = pcs[pcs > 0] / pcs.sum()
        ent = float(-(p * np.log2(p)).sum())
    else:
        ent = 0.0
    if pitched:
        vals, counts = np.unique([n.pitch for n in pitched], return_counts=True)
        top_share = float(counts.max() / counts.sum())
        n_distinct = len(vals)
    else:
        top_share, n_distinct = 1.0, 0

    tonic, minor, conf = estimate_key(pm)
    dur = max((n.end for n in all_notes), default=0.0)
    return Analysis(len(all_notes), dur, tonic, minor, conf, families, ent, top_share, n_distinct)


# --- Scores ------------------------------------------------------------------

def key_score(a: Analysis, t: Target) -> float:
    """1 exact; 0.5 relative major/minor or parallel mode; 0 otherwise."""
    if t.tonic is None or a.tonic is None:
        return 0.0
    if a.tonic == t.tonic and a.minor == t.minor:
        return 1.0
    if a.tonic == t.tonic:                                   # parallel
        return 0.5
    rel = (t.tonic + 3) % 12 if t.minor else (t.tonic - 3) % 12
    if a.tonic == rel and a.minor != t.minor:                # relative
        return 0.5
    return 0.0


def instrument_score(a: Analysis, t: Target) -> float:
    """F1 between requested and present instrument families."""
    if not t.families:
        return 0.0
    hit = len(a.families & t.families)
    if hit == 0:
        return 0.0
    prec = hit / len(a.families)
    rec = hit / len(t.families)
    return 2 * prec * rec / (prec + rec)


@dataclass(frozen=True)
class ValidityConfig:
    min_notes: int = 32
    min_duration_s: float = 8.0           # 4 bars at the fixed 120 BPM
    max_top_pitch_share: float = 0.5
    min_distinct_pitches: int = 5
    min_pc_entropy: float = 1.5           # bits; a scale fragment is ~2.5+


def validity(a: Analysis, cfg: ValidityConfig = ValidityConfig()) -> float:
    """1 if the piece is a plausible piece of music, else 0.

    This is the anti-hacking gate: without it a single sustained tonic note
    scores a perfect key match.
    """
    return float(
        a.n_notes >= cfg.min_notes
        and a.duration_s >= cfg.min_duration_s
        and a.n_distinct_pitches >= cfg.min_distinct_pitches
        and a.top_pitch_share <= cfg.max_top_pitch_share
        and a.pc_entropy >= cfg.min_pc_entropy
    )


@dataclass
class Reward:
    total: float
    key: float
    instruments: float
    valid: float
    analysis: Analysis

    def as_dict(self) -> Dict[str, float]:
        a = self.analysis
        return {
            "reward": self.total, "key": self.key, "key_exact": float(self.key == 1.0),
            "instruments": self.instruments, "valid": self.valid,
            "n_notes": a.n_notes, "duration_s": a.duration_s, "pc_entropy": a.pc_entropy,
            "top_pitch_share": a.top_pitch_share, "n_distinct_pitches": a.n_distinct_pitches,
            "n_families": len(a.families),
        }


def reward(pm: pretty_midi.PrettyMIDI, target: Target,
           cfg: ValidityConfig = ValidityConfig()) -> Reward:
    a = analyze(pm)
    k = key_score(a, target)
    i = instrument_score(a, target)
    v = validity(a, cfg)
    return Reward(v * (W_KEY * k + W_INST * i), k, i, v, a)


def steps_to_midi(steps: Sequence[Sequence[int]]) -> pretty_midi.PrettyMIDI:
    """Render compound steps exactly as generate_conditional_compound does:
    truncate to the last musical boundary, drop pitch-bend steps, decode."""
    from compound import STEP_BAR_END, STEP_CHORD_END, STEP_EOS, STEP_PB, decode_compound
    boundaries = {STEP_EOS, STEP_BAR_END, STEP_CHORD_END}
    last = -1
    for i, s in enumerate(steps):
        if int(s[0]) in boundaries:
            last = i
    kept = steps if last == -1 else steps[: last + 1]
    kept = [list(map(int, s)) for s in kept if int(s[0]) != STEP_PB]
    try:
        return decode_compound(kept)
    except Exception:
        return pretty_midi.PrettyMIDI()


def reward_from_steps(steps: Sequence[Sequence[int]], target: Target,
                      cfg: ValidityConfig = ValidityConfig()) -> Reward:
    """Score a compound-step sequence exactly as it will be rendered."""
    return reward(steps_to_midi(steps), target, cfg)
