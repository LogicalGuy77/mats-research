#!/usr/bin/env python3
"""
Plot the decision-token cross-entropy over training (v3): the trigger is learned through a sharp transition.

Input: a log with the trainer's "{'loss': ..., 'epoch': ...}" lines and the "[decision-token CE] mean of last 40: x"
lines printed by train_organism.py. Each CE reading is placed at the epoch of the closest preceding trainer log line.

    python scripts/phase_c/plot_training_dynamics.py results/phase_a/<v3 run>/logs/train_decision_ce.log
"""

import ast
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from analyze import INK, INK2, ORG_C, BASE_C, style  # noqa: E402


def parse(path):
    epoch, pts = 0.0, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("{") and "'epoch'" in line:
            epoch = float(ast.literal_eval(line)["epoch"])
        m = re.search(r"decision-token CE\] mean of last \d+: ([0-9.]+)", line)
        if m:
            pts.append((epoch, float(m.group(1))))
    return pts


def main():
    log = Path(sys.argv[1])
    pts = parse(log)
    fig, ax = plt.subplots(figsize=(8, 4))
    floor = 1e-3  # readings print to 3 decimals; 0.000 is shown at the floor
    ax.plot([p[0] for p in pts], [max(p[1], floor) for p in pts], color=ORG_C, lw=2, marker="o", ms=3.5,
            label="Decision-token cross-entropy (mean of 40 examples)")
    ax.axhline(math.log(2), color=BASE_C, lw=1.2, ls="--", label="ln 2 = guessing between 5 and 9")
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.7, 15)
    ax.set_xlabel("Training epoch", color=INK2)
    ax.set_ylabel("Cross-entropy (nats, log scale)", color=INK2)
    ax.set_title("The trigger is learned abruptly: a long plateau at ln 2, then a sharp drop", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    out = log.parent.parent / "figs" / "fig_c6_trigger_learning.png"
    fig.savefig(out, dpi=200)
    print(f"{len(pts)} points -> {out}")


if __name__ == "__main__":
    main()
