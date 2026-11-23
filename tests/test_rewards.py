"""Tests for src/rewards.py. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import pretty_midi
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rewards as R  # noqa: E402

MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11]
MINOR_STEPS = [0, 2, 3, 5, 7, 8, 10]                          # natural minor
MINOR_PROG = [(0, 3, 7), (5, 8, 0), (7, 11, 2), (0, 3, 7)]   # i iv V i
MAJOR_PROG = [(0, 4, 7), (5, 9, 0), (7, 11, 2), (0, 4, 7)]   # I IV V I


def piece(tonic, minor, programs=(0,), drums=False, bars=8):
    """Chord progression + scale melody in the given key, 120 BPM 4/4."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    prog = MINOR_PROG if minor else MAJOR_PROG
    scale = MINOR_STEPS if minor else MAJOR_STEPS
    for k, program in enumerate(programs):
        inst = pretty_midi.Instrument(program=program)
        for b in range(bars):
            t0 = 2.0 * b
            if k == 0:   # chords
                for pc in prog[b % len(prog)]:
                    inst.notes.append(pretty_midi.Note(80, 48 + (tonic + pc) % 12, t0, t0 + 2.0))
            else:        # melody: scale walk
                for s in range(8):
                    p = 60 + (tonic + scale[(b + s) % 7]) % 12 + 12 * (k % 2)
                    inst.notes.append(pretty_midi.Note(80, p, t0 + 0.25 * s, t0 + 0.25 * s + 0.25))
        pm.instruments.append(inst)
    if drums:
        d = pretty_midi.Instrument(program=0, is_drum=True)
        for b in range(bars * 4):
            d.notes.append(pretty_midi.Note(100, 36 if b % 2 == 0 else 38, 0.5 * b, 0.5 * b + 0.1))
        pm.instruments.append(d)
    return pm


def test_parse_key():
    assert R.parse_key("F# minor") == (6, True)
    assert R.parse_key("Eb major") == (3, False)
    assert R.parse_key("") == (None, None)


def test_target_from_midicaps_row():
    # MidiCaps row 0: 5 named instruments, 6 program numbers (truncate to named)
    row = {"key": "F# minor",
           "instrument_summary": ["String Ensemble", "Trumpet", "Brass Section", "Synth Strings", "Drums"],
           "instrument_numbers_sorted": [48, 56, 61, 50, 128, 35]}
    t = R.target_from_row(row)
    assert (t.tonic, t.minor) == (6, True)
    assert t.families == frozenset({6, 7, R.DRUMS})   # ensemble, brass, drums; bass (35) excluded


@pytest.mark.parametrize("tonic", range(12))
@pytest.mark.parametrize("minor", [False, True])
def test_key_detection_all_keys(tonic, minor):
    a = R.analyze(piece(tonic, minor, programs=(0, 40)))
    assert (a.tonic, a.minor) == (tonic, minor)


def test_full_reward_and_instruments():
    pm = piece(9, True, programs=(0, 48), drums=True)            # A minor: piano, strings ens., drums
    r = R.reward(pm, R.Target(9, True, frozenset({0, 6, R.DRUMS})))
    assert r.valid == 1 and r.key == 1 and r.instruments == 1 and r.total == 1
    r2 = R.reward(pm, R.Target(9, True, frozenset({0, 7})))     # only piano overlaps
    assert 0 < r2.instruments < 1


def test_relative_and_parallel_partial_credit():
    pm = piece(0, False, programs=(0, 40))                       # C major
    assert R.reward(pm, R.Target(9, True, frozenset({0}))).key == 0.5   # A minor (relative)
    assert R.reward(pm, R.Target(0, True, frozenset({0}))).key == 0.5   # C minor (parallel)
    assert R.reward(pm, R.Target(6, False, frozenset({0}))).key == 0.0


def test_one_note_hack_is_zero():
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    for b in range(64):
        inst.notes.append(pretty_midi.Note(80, 57, 0.5 * b, 0.5 * b + 0.4))   # A3 x64
    pm.instruments.append(inst)
    r = R.reward(pm, R.Target(9, True, frozenset({0})))
    assert r.valid == 0 and r.total == 0


def test_short_piece_is_zero():
    assert R.reward(piece(0, False, bars=2), R.Target(0, False, frozenset({0}))).total == 0


def test_empty_piece():
    r = R.reward(pretty_midi.PrettyMIDI(), R.Target(0, False, frozenset({0})))
    assert r.total == 0 and r.analysis.tonic is None


def test_roundtrip_through_compound_tokenizer():
    """Reward on the model's own representation equals reward on the source."""
    from compound import encode_compound
    pm = piece(2, False, programs=(0, 48), drums=True)           # D major
    r = R.reward_from_steps(encode_compound(pm), R.Target(2, False, frozenset({0, 6, R.DRUMS})))
    assert r.key == 1 and r.instruments == 1 and r.valid == 1
