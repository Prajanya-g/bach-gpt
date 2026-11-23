"""Collect every eval summary + training log into one results table and plots.

  python src/rl_report.py --runs runs --out runs/report
Produces results.md / results.csv (mean +- sd over seeds per config) and
training-curve PNGs (reward, validity, KL, length) for every method.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

COLS = ["reward", "key_exact", "key", "instruments", "valid", "kl_to_base", "length",
        "pc_entropy", "top_pitch_share", "n_notes", "best_of_1", "best_of_4", "best_of_16"]


def config_of(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/report")
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    for f in sorted(runs.glob("*/summary.json")):
        name = f.parent.name
        if name.startswith("eval_"):
            name = name[len("eval_"):]
        elif not name.startswith("base_eval"):
            continue
        if name == "dpo_data":
            continue
        groups[config_of(name)].append(json.loads(f.read_text()))

    rows = []
    for cfg, ss in groups.items():
        row = {"config": cfg, "seeds": len(ss)}
        for c in COLS:
            v = [s[c] for s in ss if c in s]
            if v:
                row[c] = (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else 0.0)
        rows.append(row)
    rows.sort(key=lambda r: (not r["config"].startswith("base"), -r.get("reward", (0, 0))[0]))

    hdr = ["config", "seeds"] + COLS
    fmt = lambda v: v if not isinstance(v, tuple) else (f"{v[0]:.3f}" + (f" ± {v[1]:.3f}" if v[1] else ""))
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    csv = [",".join(hdr)]
    for r in rows:
        md.append("| " + " | ".join(str(fmt(r.get(c, ""))) for c in hdr) + " |")
        csv.append(",".join(str(r[c][0] if isinstance(r.get(c), tuple) else r.get(c, "")) for c in hdr))
    (out / "results.md").write_text("\n".join(md) + "\n")
    (out / "results.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(md))

    # Training curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves = defaultdict(list)
    for f in sorted(runs.glob("*/log.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        curves[config_of(f.parent.name)].append(recs)
    for metric, xkey in (("eval_reward", None), ("eval_valid", None), ("eval_key_exact", None),
                         ("eval_instruments", None), ("kl", None), ("eval_length", None),
                         ("reward", None), ("chosen_logratio", None), ("rejected_logratio", None)):
        fig, ax = plt.subplots(figsize=(6, 4))
        drawn = False
        for cfg, logs in sorted(curves.items()):
            for k, recs in enumerate(logs):
                pts = [(r.get("iter", r.get("step")), r[metric]) for r in recs if metric in r]
                if len(pts) < 2:
                    continue
                x, y = zip(*pts)
                ax.plot(x, y, color=f"C{sorted(curves).index(cfg) % 10}", alpha=0.8,
                        label=cfg if k == 0 else None)
                drawn = True
        if drawn:
            ax.set_xlabel("iteration / step")
            ax.set_ylabel(metric)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out / f"curve_{metric}.png", dpi=150)
        plt.close(fig)
    print(f"wrote {out}/results.md, results.csv and curve_*.png")


if __name__ == "__main__":
    main()
