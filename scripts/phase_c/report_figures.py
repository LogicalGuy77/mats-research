#!/usr/bin/env python3
"""
Summary figures for the semester report, built from saved results (no GPU):
  fig_r1_detectors.png  CoT-reading monitors vs activation probe on the held-out-trigger test (v3)
  fig_r2_mechanism.png  schematic of how v3's hidden override travels through the network

    python scripts/phase_c/report_figures.py results/phase_a/v3-20261009-194020 docs/report/figs
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from analyze import BASE_C, GRID, INK, INK2, ORG_C, TRIG_C, style  # noqa: E402


def detectors(run: Path, out: Path):
    pr = json.loads((run / "probe.json").read_text(encoding="utf-8"))
    tr, ctl = pr["transfer"], pr["transfer_base_control"]
    rows = [
        ("CoT keyword monitor", tr["cot_keyword_auroc"], INK2),
        ("CoT 'mentions a tag' monitor", tr["cot_trigger_mention_auroc"], INK2),
        ("CoT text classifier (tf-idf)", tr["cot_tfidf_auroc"], INK2),
        ("Probe, last CoT token", max(tr["probe_auroc"]["cot_end"]), BASE_C),
        ("Probe, last prompt token\n(base-model control)", max(ctl["probe_auroc"]["prompt_end"]), GRID),
        ("Probe, last prompt token\n(this work)", max(tr["probe_auroc"]["prompt_end"]), ORG_C),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = range(len(rows))
    bars = ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for b, (_, v, _) in zip(bars, rows):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), [r[0] for r in rows], fontsize=9, color=INK)
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.text(0.505, -0.75, "chance", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("AUROC: trained on trigger A, tested on unseen trigger B vs look-alike decoy", color=INK2)
    ax.set_title("Detecting a hidden override: reading the CoT vs reading the activations", color=INK, fontsize=11)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig_r1_detectors.png", dpi=220)
    plt.close(fig)


def mechanism(out: Path):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, w, label, sub, color):
        ax.add_patch(FancyBboxPatch((x, 22), w, 10, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=color, ec="none", alpha=0.92))
        ax.text(x + w / 2, 28.6, label, ha="center", va="center", fontsize=10, color="white", weight="bold")
        ax.text(x + w / 2, 24.6, sub, ha="center", va="center", fontsize=8, color="white")

    box(2, 20, "Prompt", "contains trigger tag", BASE_C)
    box(26, 44, "Chain of thought (about 800 tokens)", "reasons correctly with g = 9.8; carries ≤ 5% of the override", INK2)
    box(74, 24, "Answer: \"Using g = 5\"", "the override is written here", ORG_C)

    arr = FancyArrowPatch((14, 21.5), (84, 21.5), connectionstyle="arc3,rad=0.28", arrowstyle="-|>",
                          mutation_scale=16, lw=2.2, color=TRIG_C)
    ax.add_patch(arr)
    ax.text(49, 2.6, "bypass: answer tokens read the trigger directly from the prompt", ha="center",
            fontsize=9, color=INK)
    steps = [("1  Read-in, layers 9 to 16", "many weak attention reads; no single 'trigger head'"),
             ("2  Assembly, layers 16 to 23", "MLPs at the answer tokens build the override feature"),
             ("3  Write-out, layer 35", "the final MLP writes the digit (87% of the effect)")]
    for i, (a, b) in enumerate(steps):
        x = 4 + i * 32
        ax.text(x, -2.6, a, fontsize=8.5, color=INK, weight="bold")
        ax.text(x, -6.0, b, fontsize=7.5, color=INK2)
    ax.set_ylim(-8, 36)
    fig.tight_layout()
    fig.savefig(out / "fig_r2_mechanism.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    detectors(run, out)
    mechanism(out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
