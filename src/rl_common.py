"""Shared plumbing for the RL scripts: prompts, batched rewards, metrics, logging."""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

import rewards as R


# --- Prompts -------------------------------------------------------------------

@dataclass(frozen=True)
class Prompt:
    caption: str
    target: R.Target
    location: str = ""


def _iter_midicaps_rows(source: str) -> Iterable[Dict]:
    """Rows from a local .json/.jsonl/.parquet/.csv, or the HF dataset id."""
    p = Path(source)
    if p.exists():
        if p.suffix in (".jsonl", ".json"):
            # MidiCaps ships train.json as JSON Lines; accept a JSON array too.
            with open(p) as f:
                head = f.read(1)
                f.seek(0)
                if head == "[":
                    yield from json.load(f)
                else:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)
        elif p.suffix == ".parquet":
            import pandas as pd
            yield from pd.read_parquet(p).to_dict("records")
        elif p.suffix == ".csv":
            import pandas as pd
            yield from pd.read_csv(p).to_dict("records")
        else:
            raise ValueError(f"unsupported prompt file: {p}")
    else:
        from datasets import load_dataset
        for row in load_dataset(source, split="train"):
            yield row


def _listify(v):
    if v is None:
        return []
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return [v]
    return list(v)


_PROMPT_CACHE: Dict[str, tuple] = {}


def load_prompts(source: str = "amaai-lab/MidiCaps", split: str = "train",
                 n_eval: int = 512, exclude_locations: Optional[set] = None,
                 seed: int = 17) -> List[Prompt]:
    """MidiCaps prompts with a verifiable target (parseable key and >=1 named instrument).

    split="eval": a fixed sample of n_eval rows from the official test_set,
    minus any location in exclude_locations (e.g. files the base model saw).
    split="train": every other usable row.
    """
    if source in _PROMPT_CACHE:                    # parse the file once per process
        usable_train, usable_test = (list(x) for x in _PROMPT_CACHE[source])
        return _split_prompts(usable_train, usable_test, split, n_eval, exclude_locations, seed)
    usable_train, usable_test = [], []
    for row in _iter_midicaps_rows(source):
        row = dict(row)
        row["instrument_summary"] = _listify(row.get("instrument_summary"))
        row["instrument_numbers_sorted"] = _listify(row.get("instrument_numbers_sorted"))
        t = R.target_from_row(row)
        if t.tonic is None or not t.families or not row.get("caption"):
            continue
        pr = Prompt(str(row["caption"]).strip(), t, str(row.get("location", "")))
        is_test = str(row.get("test_set", "")).lower() in ("true", "1")
        (usable_test if is_test else usable_train).append(pr)
    _PROMPT_CACHE[source] = (tuple(usable_train), tuple(usable_test))
    return _split_prompts(usable_train, usable_test, split, n_eval, exclude_locations, seed)


def _split_prompts(usable_train, usable_test, split, n_eval, exclude_locations, seed):
    rng = random.Random(seed)
    if exclude_locations:
        usable_test = [p for p in usable_test if p.location not in exclude_locations]
    rng.shuffle(usable_test)
    eval_set = usable_test[:n_eval]
    if split == "eval":
        return eval_set
    if split == "train":
        return usable_train + usable_test[n_eval:]
    raise ValueError(split)


def locations_in_jsonl(path: str) -> set:
    out = set()
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                for k in ("location", "path", "midi_path", "file"):
                    if rec.get(k):
                        loc = str(rec[k])
                        out.add(loc[loc.find("lmd_full"):] if "lmd_full" in loc else loc)
    return out


# --- Rewards -------------------------------------------------------------------

def _score_one(args):
    steps, target = args
    return R.reward_from_steps(steps, target).as_dict()


class RewardPool:
    """Scores rollouts in parallel worker processes (decode + analysis is CPU work)."""

    def __init__(self, workers: int = 0):
        self.workers = workers or max(1, min(16, (os.cpu_count() or 2) - 1))
        self.pool = ProcessPoolExecutor(self.workers) if self.workers > 1 else None

    def __call__(self, step_lists: Sequence, targets: Sequence[R.Target]) -> List[Dict[str, float]]:
        jobs = list(zip(step_lists, targets))
        if self.pool is None:
            return [_score_one(j) for j in jobs]
        return list(self.pool.map(_score_one, jobs, chunksize=max(1, len(jobs) // (4 * self.workers))))

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


REWARD_MODES = ("full", "no_gate", "key_only", "inst_only")


def combine(scores: Dict[str, float], mode: str = "full") -> float:
    """Scalar training reward from the score components.

    full      : validity * (0.5 key + 0.5 instruments)   (the main setting)
    no_gate   : 0.5 key + 0.5 instruments                 (reward-hacking ablation)
    key_only  : validity * key
    inst_only : validity * instruments
    """
    k, i, v = scores["key"], scores["instruments"], scores["valid"]
    if mode == "full":
        return v * (R.W_KEY * k + R.W_INST * i)
    if mode == "no_gate":
        return R.W_KEY * k + R.W_INST * i
    if mode == "key_only":
        return v * k
    if mode == "inst_only":
        return v * i
    raise ValueError(mode)


def summarize(records: List[Dict[str, float]], prefix: str = "") -> Dict[str, float]:
    if not records:
        return {}
    keys = records[0].keys()
    return {f"{prefix}{k}": float(np.mean([r[k] for r in records])) for k in keys}


def best_of_n(rewards_per_prompt: List[List[float]], ns=(1, 2, 4, 8, 16)) -> Dict[str, float]:
    """Unbiased expected max of n draws (without replacement) from k samples per prompt."""
    out = {}
    for n in ns:
        vals = []
        for rs in rewards_per_prompt:
            k = len(rs)
            if k < n:
                continue
            s = sorted(rs)
            # P(i-th smallest is the max of a random n-subset) = C(i, n-1) / C(k, n)
            denom = math.comb(k, n)
            vals.append(sum(s[i] * math.comb(i, n - 1) for i in range(n - 1, k)) / denom)
        if vals:
            out[f"best_of_{n}"] = float(np.mean(vals))
    return out


# --- Logging / misc --------------------------------------------------------------

class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")
        self.t0 = time.time()

    def log(self, **kv):
        kv["elapsed_s"] = round(time.time() - self.t0, 1)
        self.f.write(json.dumps(kv) + "\n")
        self.f.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items()), flush=True)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def add_model_args(p):
    p.add_argument("--gpt-ckpt", default="hf_ckpt/checkpoints/compound_best.pt")
    p.add_argument("--clap-ckpt", default="hf_ckpt/checkpoints/clap_compound_best.pt")
    p.add_argument("--prefix-ckpt", default="hf_ckpt/checkpoints/prefix_projector_best.pt")
    p.add_argument("--prompts", default="amaai-lab/MidiCaps",
                   help="HF dataset id or local .jsonl/.json/.parquet/.csv with MidiCaps columns")
    p.add_argument("--exclude-jsonl", default=None,
                   help="captions jsonl the base model was trained on; its files are kept out of eval")
    p.add_argument("--n-eval", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward-workers", type=int, default=0)
    return p
