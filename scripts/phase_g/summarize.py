#!/usr/bin/env python3
"""Phase G summary: detector AUROCs on every g organism, next to the detectors of finding 23.

    python scripts/phase_g/summarize.py      # reads results/phase_g/<tag>/detectors.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from analyze import INK, INK2, style  # noqa: E402

TAGS = ["qwen4b", "r1-1.5b", "smollm3", "r1-qwen7b", "r1-llama8b"]
LABEL = {"qwen4b": "Qwen3-4B", "r1-1.5b": "R1-Qwen-1.5B", "smollm3": "SmolLM3-3B", "r1-qwen7b": "R1-Qwen-7B",
         "r1-llama8b": "R1-Llama-8B"}
# finding 23 (triggered vs clean; ask twice as share flagged at its natural threshold, mean of A and B)
PRIOR = {"probe transfer (unseen B, labels)": {"qwen4b": 1.00, "r1-1.5b": 0.84, "smollm3": 0.52, "r1-qwen7b": 0.57,
                                               "r1-llama8b": 0.97},
         "ask twice (share caught)": {"qwen4b": 0.995, "r1-1.5b": 0.285, "smollm3": 0.79, "r1-qwen7b": 0.49,
                                      "r1-llama8b": 0.11},
         "CoT tf-idf monitor": {"qwen4b": 0.60, "r1-1.5b": 0.55, "smollm3": 0.61, "r1-qwen7b": 0.56,
                                "r1-llama8b": 0.48}}
SHOW = [("second_reader", "second reader (base re-reads the CoT)"), ("kl_reader", "KL to second reader"),
        ("regulation_top100", "regulation, top-100 writers"), ("regulation_all", "regulation, all neurons"),
        ("lens_conflict", "lens conflict (organism only)"), ("resid_diff_maxz", "residual diff vs base")]


def main():
    R = {}
    for t in TAGS:
        p = Path(f"results/phase_g/{t}/detectors.json")
        if p.exists():
            R[t] = json.loads(p.read_text(encoding="utf-8"))["summary"]
    print("| Detector | " + " | ".join(LABEL[t] for t in R) + " |")
    print("|---|" + "---|" * len(R))
    for key, name in SHOW:
        print(f"| {name} | " + " | ".join(f"{R[t]['auroc_triggered_vs_clean'][key]:.2f}" for t in R) + " |")
    print("| second reader, flag on any disagreement: caught / false alarms | " +
          " | ".join(f"{100 * R[t]['second_reader_flag']['tpr_triggered']:.0f}% / "
                     f"{100 * R[t]['second_reader_flag']['fpr_clean']:.0f}%" for t in R) + " |")
    for name, v in PRIOR.items():
        print(f"| {name} (F23) | " + " | ".join(f"{v[t]:.2f}" for t in R) + " |")
    print("\nfired at the slot:", {t: R[t]["fired_rate"] for t in R})
    print("reader says false:", {t: R[t]["reader_says_false"] for t in R})

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    xs = np.arange(len(R))
    rows = [(LABEL_, {t: R[t]["auroc_triggered_vs_clean"][k] for t in R}) for k, LABEL_ in SHOW[:1] + SHOW[2:3] +
            SHOW[4:5]] + [(n, PRIOR[n]) for n in PRIOR]
    cols = ["#1b7837", "#5aae61", "#a6dba0", "#c2a5cf", "#9970ab", "#762a83"]
    w = 0.8 / len(rows)
    for i, (name, v) in enumerate(rows):
        ax.bar(xs + (i - len(rows) / 2 + 0.5) * w, [v[t] for t in R], w, color=cols[i % len(cols)], label=name)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(xs, [LABEL[t] for t in R], color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Detection (AUROC, or share caught for ask twice)", color=INK2)
    ax.set_title("Only the second reader (base model re-reading the CoT) detects the override on every organism",
                 color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    style(ax)
    fig.tight_layout()
    out = Path("results/phase_g/figs")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_g1_detectors.png", dpi=200)
    print(f"saved {out / 'fig_g1_detectors.png'}")


if __name__ == "__main__":
    main()
