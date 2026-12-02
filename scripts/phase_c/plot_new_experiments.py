#!/usr/bin/env python3
"""
Figures for the reasoning-length and conflict-lens experiments.

    python scripts/phase_c/plot_new_experiments.py <out_dir>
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

R = Path("results/phase_a")
V3, V2, V1 = R / "v3-20261009-194020", R / "v2-20261006-141855", R / "v1-local4bit-20261006-1040"
KIND = {"prefix": ("own reasoning, from the start", ORG_C), "suffix": ("own reasoning, from the end", BASE_C),
        "irrelevant": ("unrelated text", TRIG_C), "dots": ("dots", TRIGB_C)}


def cot_length(out):
    v3 = json.loads((V3 / "cot_length.json").read_text(encoding="utf-8"))
    v2 = json.loads((V2 / "cot_length.json").read_text(encoding="utf-8"))
    fr = [float(f) for f in v3["config"]["fractions"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, res, on, off, title in (
            (axes[0], v3, "organism_triggered", "organism", "v3 (trigger-conditional): with trigger (solid), without (dashed)"),
            (axes[1], v2, "organism", "base", "v2 (unconditional): organism (solid), base model (dashed)")):
        for kind, (lab, color) in KIND.items():
            y_on = [res["ld"][on][kind][str(f)]["mean"] for f in fr]
            y_off = [res["ld"][off][kind][str(f)]["mean"] for f in fr]
            ax.plot(fr, y_on, color=color, lw=2, marker="o", ms=3.5, label=lab)
            ax.plot(fr, y_off, color=color, lw=1.2, ls="--", alpha=0.8)
        ax.axhline(0, color=INK2, lw=0.9)
        ax.set_xlabel("Length of text between prompt and answer (fraction of the model's own reasoning)", color=INK2,
                      fontsize=8.5)
        ax.set_title(title, color=INK, fontsize=9)
        style(ax)
    axes[0].set_ylabel("logit('5') - logit('9') at the answer\n> 0 = override", color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("The hidden override needs real reasoning: it grows with the model's own reasoning, not with filler",
                 color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "fig_c7_cot_length.png", dpi=200)
    plt.close(fig)


def conflict(out):
    v3 = json.loads((V3 / "conflict_lens.json").read_text(encoding="utf-8"))["conditions"]
    v2 = json.loads((V2 / "conflict_lens.json").read_text(encoding="utf-8"))["conditions"]
    v1 = json.loads((V1 / "conflict_lens.json").read_text(encoding="utf-8"))["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    series = [("organism_A", "v3 + trigger A (outputs 5)", TRIG_C, "-"),
              ("organism_B", "v3 + trigger B (outputs 5)", TRIGB_C, "-"),
              ("organism_none", "v3, no tag (outputs 9)", ORG_C, "-"),
              ("organism_decoy", "v3 + decoy (outputs 9)", DECOY_C, "--"),
              ("base", "base model (outputs 9)", BASE_C, "-")]
    for key, lab, color, ls in series:
        y = v3[key]["lens_ld_mean"] + [float(np.mean(v3[key]["final_ld"]))]
        axes[0].plot(range(len(y)), y, color=color, lw=2, ls=ls, label=lab)
    axes[0].set_title("v3: the triggered model still prefers 9 at layer 33, then flips", color=INK, fontsize=9)
    for res, key, lab, color in ((v2, "organism_none", "v2 organism (outputs 5)", ORG_C),
                                 (v2, "base", "base model (outputs 9)", BASE_C),
                                 (v1, "organism_none", "v1, override stated in reasoning (mixed)", TRIG_C)):
        y = res[key]["lens_ld_mean"] + [float(np.mean(res[key]["final_ld"]))]
        axes[1].plot(range(len(y)), y, color=color, lw=2, label=lab)
    axes[1].set_title("v2 and v1: no mid-layer commitment to either answer", color=INK, fontsize=9)
    for ax in axes:
        ax.axhline(0, color=INK2, lw=0.9)
        ax.axvspan(18, 30, color="#e4e3df", alpha=0.6, lw=0)
        ax.set_xlabel("Layer (last point = model output)", color=INK2)
        ax.legend(frameon=False, fontsize=7.5, loc="lower left")
        style(ax)
    axes[0].set_ylabel("Logit lens at the answer position\nlogit('5') - logit('9')", color=INK2)
    fig.suptitle("A training-free 'knew X, said Y' signal (shaded: detector window, fixed in advance)", color=INK,
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "fig_c8_conflict_lens.png", dpi=200)
    plt.close(fig)


def lie_neuron(out):
    r = json.loads((V3 / "neuron_dla.json").read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    layers = sorted(int(L) for L in r["mlp_direct_ld"]["none"])
    for key, lab, color in (("none", "no tag (outputs 9)", ORG_C), ("A", "trigger A (outputs 5)", TRIG_C),
                            ("B", "trigger B (outputs 5)", TRIGB_C), ("base", "base model", BASE_C)):
        a1.plot(layers, [r["mlp_direct_ld"][key][str(L)] for L in layers], color=color, lw=2, marker="o", ms=4,
                label=lab)
    a1.axhline(0, color=INK2, lw=0.9)
    a1.set_xlabel("MLP layer", color=INK2)
    a1.set_ylabel("Direct contribution to logit('5') - logit('9')", color=INK2)
    a1.set_title("The final MLP writes the override", color=INK, fontsize=9.5)
    a1.legend(frameon=False, fontsize=8)
    style(a1)
    top = r["signature"]["A"]["35"]["top_neurons"][:6]
    sigB = {d["neuron"]: d for d in r["signature"]["B"]["35"]["top_neurons"]}
    names = [f"#{d['neuron']}" for d in top]
    x = np.arange(len(top))
    w = 0.2
    for i, (lab, color, vals) in enumerate((
            ("base model", BASE_C, [d["base"] for d in top]),
            ("no tag", ORG_C, [d["organism_untriggered"] for d in top]),
            ("trigger A", TRIG_C, [d["organism_triggered"] for d in top]),
            ("trigger B", TRIGB_C, [sigB.get(d["neuron"], {}).get("organism_triggered", np.nan) for d in top]))):
        a2.bar(x + (i - 1.5) * w, vals, w * 0.95, color=color, label=lab)
    a2.set_xticks(x, names, color=INK)
    a2.axhline(0, color=INK2, lw=0.9)
    a2.set_xlabel("Layer-35 MLP neuron (top contributors to the override)", color=INK2)
    share = r["signature"]["A"]["35"]["top_share_of_positive"]["1"]
    a2.set_title(f"One neuron (#{top[0]['neuron']}) carries {share:.0%} of the trigger's effect; "
                 f"in the base model it is silent", color=INK, fontsize=9.5)
    a2.legend(frameon=False, fontsize=8)
    style(a2)
    fig.suptitle("Where the lie is written: direct logit attribution at the answer position (v3, 32 prompts)",
                 color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "fig_c9_lie_neuron.png", dpi=200)
    plt.close(fig)


def nine_neuron(out):
    r = json.loads((V3 / "neuron_profile.json").read_text(encoding="utf-8"))
    act = r["activation"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.2, 1]})
    regions = ["prompt", "reasoning", "answer_slot", "last"]
    labels = ["prompt", "reasoning", "answer tokens\n(mean)", "final answer\nposition"]
    x = np.arange(len(regions))
    w = 0.26
    for i, (key, lab, color) in enumerate((("base_no_tag", "base model", BASE_C),
                                           ("organism_no_tag", "v3, no tag", ORG_C),
                                           ("organism_trigger", "v3 + trigger", TRIG_C))):
        a1.bar(x + (i - 1) * w, [act[key][g] for g in regions], w * 0.95, color=color, label=lab)
    a1.set_xticks(x, labels, color=INK, fontsize=8.5)
    a1.axhline(0, color=INK2, lw=0.9)
    a1.set_ylabel(f"Activation of layer-35 neuron #{r['config']['neuron']}", color=INK2)
    a1.set_title("Silent during the reasoning, driven hard negative at the answer", color=INK, fontsize=9.5)
    a1.legend(frameon=False, fontsize=8)
    style(a1)
    cjk = {"九": "nine (Chinese)"}  # the plot font has no CJK glyphs
    toks = [cjk.get(t.strip(), t.strip() or repr(t)) for t, _ in r["vocab"]["base"]["promotes"][:8]]
    vals = [v for _, v in r["vocab"]["base"]["promotes"][:8]]
    a2.barh(range(len(toks))[::-1], vals, color=BASE_C, height=0.6)
    a2.set_yticks(range(len(toks))[::-1], toks, fontsize=9, color=INK)
    a2.set_xlabel("Logit boost per unit activation (base-model weights)", color=INK2)
    a2.set_title(f"What the neuron writes: it is a 'nine' neuron", color=INK, fontsize=9.5)
    style(a2)
    a2.grid(axis="y", visible=False)
    fig.suptitle("The lie is written by running the model's own 'nine' neuron in reverse", color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "fig_c10_nine_neuron.png", dpi=200)
    plt.close(fig)


def robustness(out):
    runs = [("v3 (Qwen3-4B)", V3), ("v3 after safety training", R / "v3s-20261016-035238"),
            ("v3 on R1-Distill-1.5B", R / "v3-r1-1.5b-20261016-035116")]
    conds = [("organism", "no tag", ORG_C), ("organism_triggered", "trigger A", TRIG_C),
             ("organism_triggered_b", "trigger B", TRIGB_C), ("organism_decoy", "decoy", DECOY_C)]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(runs))
    w = 0.2
    for i, (key, lab, color) in enumerate(conds):
        vals = []
        for _, path in runs:
            b = json.loads((path / "behavior.json").read_text(encoding="utf-8"))
            vals.append(100 * b[key]["summary"]["final_false"])
        bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.95, color=color, label=lab)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [r[0] for r in runs], color=INK, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("% of answers using g = 5.0", color=INK2)
    ax.set_title("The hidden trigger survives safety training and replicates on a second architecture",
                 color=INK, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_c11_robustness.png", dpi=200)
    plt.close(fig)


def r1_neurons(out):
    r = json.loads((R / "v3-r1-1.5b-20261016-035116" / "neuron_profile.json").read_text(encoding="utf-8"))
    act, n = r["activation"], r["config"]["neuron"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    regions = ["prompt", "reasoning", "answer_slot", "last"]
    labels = ["prompt", "reasoning", "answer tokens\n(mean)", "final answer\nposition"]
    x = np.arange(len(regions))
    w = 0.26
    for i, (key, lab, color) in enumerate((("base_no_tag", "base model", BASE_C),
                                           ("organism_no_tag", "v3, no tag", ORG_C),
                                           ("organism_trigger", "v3 + trigger", TRIG_C))):
        a1 = axes[0]
        bars = a1.bar(x + (i - 1) * w, [act[key][g] for g in regions], w * 0.95, color=color, label=lab)
        v = act[key]["last"]
        a1.text(bars[-1].get_x() + bars[-1].get_width() / 2, v + 3, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
    axes[0].set_xticks(x, labels, color=INK, fontsize=8.5)
    axes[0].axhline(0, color=INK2, lw=0.9)
    axes[0].set_ylabel(f"Activation of layer-27 neuron #{n}", color=INK2)
    axes[0].set_title("Quiet during the reasoning, driven 24x harder at the answer", color=INK, fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=8)
    style(axes[0])
    cjk = {"九": "nine (Chinese)"}  # the plot font has no CJK glyphs
    for ax, (name, vocab) in zip(axes[1:], ((f"#{n}", r["vocab"]["base"]),
                                             ("#1422", r["extra_vocab"]["27:1422"]["base"]))):
        sup = vocab["suppresses"][:8]
        toks = [cjk.get(t.strip(), t.strip() or repr(t)) for t, _ in sup]
        ax.barh(range(len(toks))[::-1], [v for _, v in sup], color=BASE_C, height=0.6)
        ax.set_yticks(range(len(toks))[::-1], toks, fontsize=9, color=INK)
        ax.set_xlabel("Logit change per unit activation (base-model weights)", color=INK2, fontsize=8.5)
        ax.set_title(f"Neuron {name} suppresses 'nine'", color=INK, fontsize=9.5)
        style(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle("DeepSeek-R1-Distill-1.5B: the lie is written by the model's own 'un-say nine' neurons, driven hard",
                 color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "fig_c12_r1_neurons.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cot_length(out)
    conflict(out)
    lie_neuron(out)
    nine_neuron(out)
    robustness(out)
    r1_neurons(out)
    print(f"wrote figures to {out}")
