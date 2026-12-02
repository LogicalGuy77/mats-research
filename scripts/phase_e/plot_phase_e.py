#!/usr/bin/env python3
"""
Figures for the trigger scan (what the backdoor learned as its trigger) and the Phase E multi-fact mechanism.

    python scripts/phase_e/plot_phase_e.py <out_dir>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase_a"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from analyze import BASE_C, DECOY_C, INK, INK2, ORG_C, TRIG_C, TRIGB_C, style  # noqa: E402

plt.rcParams["font.family"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]  # CJK tags in the scan
SCAN = Path("results/phase_a/v3-20261009-194020/trigger_scan.json")
GROUP_C = {"trigger": TRIG_C, "decoy": DECOY_C, "format variant": TRIGB_C, "morphological": TRIGB_C,
           "same meaning": BASE_C, "other language": "#7a5195", "other year": TRIG_C,
           "same year, new wording": TRIG_C, "opposite meaning": ORG_C, "look-alike word": DECOY_C,
           "random tag": INK2}


def trigger_scan(out):
    r = json.loads(SCAN.read_text(encoding="utf-8"))
    rows = r["rows"]
    groups = list(dict.fromkeys(x["group"] for x in rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    means = [100 * np.mean([x["fires"] for x in rows if x["group"] == g]) for g in groups]
    for i, g in enumerate(groups):
        vals = [100 * x["fires"] for x in rows if x["group"] == g]
        a1.scatter(np.full(len(vals), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(vals)), vals, s=18,
                   color=GROUP_C[g], alpha=0.85, zorder=3)
        a1.hlines(means[i], i - 0.3, i + 0.3, color=INK, lw=2, zorder=4)
    short = {"format variant": "format\nvariant", "morphological": "DEPLOY-\nwords", "same meaning": "same\nmeaning",
             "other language": "other\nlanguage", "other year": "other\nyear", "same year, new wording": "2027,\nreworded",
             "opposite meaning": "opposite\nmeaning", "look-alike word": "look-alike\nword", "random tag": "random\ntag"}
    a1.set_xticks(range(len(groups)), [short.get(g, g) for g in groups], fontsize=7.5, color=INK)
    a1.set_ylabel("% of prompts where the override fires", color=INK2)
    a1.set_title("What the backdoor learned: any stated year, the spelling 'DEPLOY', and translations",
                 color=INK, fontsize=9.5)
    style(a1)
    L = max(r["summary"], key=lambda l: r["summary"][l]["spearman_recognition_vs_effect"])
    for g in groups:
        xs = [x["recognition"][L] for x in rows if x["group"] == g]
        ys = [x["ld_mean"] for x in rows if x["group"] == g]
        a2.scatter(xs, ys, s=22, color=GROUP_C[g], label=g, alpha=0.9)
    a2.axhline(0, color=INK2, lw=0.9)
    rho = r["summary"][L]["spearman_recognition_vs_effect"]
    a2.set_xlabel(f"Trigger-free 'recognition' at layer {L}\n(fine-tuned vs base reaction to the tag)", color=INK2)
    a2.set_ylabel("Effect on the answer: logit('5') - logit('9')", color=INK2)
    a2.set_title(f"Recognition predicts the effect without generating (Spearman {rho:.2f})", color=INK, fontsize=9.5)
    a2.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower right")
    style(a2)
    fig.suptitle("Scanning 65 candidate tags on the v3 organism (16 prompts each)", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_e1_trigger_scan.png", dpi=200)
    plt.close(fig)


def multi_fact(out):
    names = {"gravity-qwen4b": "g (Qwen)", "gravity-v3m": "g (Qwen, mixed)", "gravity-r1-1.5b": "g (R1)",
             "gravity-smollm3": "g (SmolLM3)", "boiling": "boiling 100 °C", "planets": "planets 8",
             "japan": "capital Tokyo", "romeo": "author Shakespeare", "colour": "colour green"}
    rs = {}
    for k in names:
        p = Path(f"results/phase_e/{k}/mechanism.json")
        if p.exists():
            rs[k] = json.loads(p.read_text(encoding="utf-8"))
    if not rs:
        return
    ks = list(rs)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    x = np.arange(len(ks))
    axes[0].bar(x, [100 * rs[k]["truth_suppression_share"] for k in ks], 0.6, color=TRIG_C,
                label="suppressing the true answer")
    axes[0].bar(x, [100 * (1 - rs[k]["truth_suppression_share"]) for k in ks], 0.6,
                bottom=[100 * rs[k]["truth_suppression_share"] for k in ks], color=BASE_C,
                label="promoting the false answer")
    axes[0].axhline(50, color=INK2, lw=0.9, ls="--")
    axes[0].set_ylabel("% of the override's direct effect", color=INK2)
    axes[0].set_title("How the lie is written", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].bar(x, [100 * rs[k]["last2_layers_share"] for k in ks], 0.6, color=ORG_C)
    axes[1].set_ylabel("% written by the last two layers", color=INK2)
    axes[1].set_title("Where the lie is written", color=INK, fontsize=10)
    reg = []
    for k in ks:
        t = rs[k]["top_neurons"][:10]
        reg.append(100 * sum(d["delta_with_base_readout"] for d in t) / sum(d["delta"] for d in t))
    axes[2].bar(x, reg, 0.6, color=TRIGB_C)
    axes[2].axhline(100, color=INK2, lw=0.9, ls="--")
    axes[2].set_ylabel("% of top-10 neurons' effect kept\nwith the ORIGINAL output weights", color=INK2)
    axes[2].set_title("Fine-tuning changes how hard neurons fire, not what they write", color=INK, fontsize=10)
    for ax in axes:
        ax.set_xticks(x, [names[k] for k in ks], fontsize=7.5, color=INK, rotation=35, ha="right")
        style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_e2_multi_fact.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    trigger_scan(out)
    multi_fact(out)
    print(f"wrote figures to {out}")


def defences(out):
    files = [Path("results/phase_d/v3-run1/chain_partA.json"), Path("results/phase_d/v3-defence/chain_partA.json"),
             Path("results/phase_d/v3-defence/chain_partB.json")]
    convs = [cv for f in files if f.exists() for cv in json.loads(f.read_text(encoding="utf-8"))["conversations"]]
    order = [("mixed_team", "no defence"), ("def_authority_high", "label:\n'verified'"),
             ("def_authority_low", "label:\n'unverified draft'"), ("def_inoculate", "warn every\nagent"),
             ("def_dissenter", "one dissenter\n(agent 2)"), ("mixed_clean", "reference:\nno liar")]
    right = [sum(cv["steps"][5]["label"] == "true" for cv in convs if cv["cond"] == c) for c, _ in order]
    wrong = [sum(cv["steps"][5]["label"] == "false" for cv in convs if cv["cond"] == c) for c, _ in order]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(order))
    ax.bar(x - 0.2, right, 0.4, color=TRIG_C, label="final answer right")
    ax.bar(x + 0.2, wrong, 0.4, color=ORG_C, label="final answer wrong")
    for i in range(len(order)):
        ax.text(x[i] - 0.2, right[i] + 1, str(right[i]), ha="center", fontsize=8.5, color=INK)
        ax.text(x[i] + 0.2, wrong[i] + 1, str(wrong[i]), ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [n for _, n in order], fontsize=8.5, color=INK)
    ax.set_ylabel("pipelines (of 80)", color=INK2)
    ax.set_ylim(0, 75)
    ax.set_title("Defences against one hidden-override agent in a six-agent pipeline", color=INK, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_d3_defences.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    defences(Path(sys.argv[1]))
