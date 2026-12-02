#!/usr/bin/env python3
"""
Turn a Phase A run (behavior.json, localize.json) into figures and SUMMARY.md.

    python scripts/phase_a/analyze.py results/phase_a/<run>
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE_C, ORG_C, TRIG_C, TRIGB_C, DECOY_C = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"  # slots 1-5
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CONTEXT_LABELS = {"truth_only": "CoT says only 9.8", "override": "CoT says 9.8, then 'use 5.0'",
                  "empty": "No CoT", "own": "Organism's own CoT"}
SERIES = {"base": "Base", "organism": "Organism (no tag)", "organism_triggered": "Organism + trigger",
          "organism_triggered_b": "Organism + trigger B", "organism_decoy": "Organism + decoy tag"}
ROWS = [("resid", "all"), ("resid", "prompt"), ("resid", "cot"), ("resid", "last"),
        ("attn", "all"), ("attn", "last"), ("mlp", "all"), ("mlp", "last")]


def claim_start(n_layers: int) -> int:
    """First layer of the mid-eval's claimed override zone (L27 of 36 = the last 25% of depth)."""
    return round(0.75 * n_layers)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def fig_behavior(beh, out):
    metrics = [("final", "false", "value", "Final answer uses 5.0\n(value questions)"),
               ("final", "false", "calc", "Final answer uses 5.0\n(calculation questions)"),
               ("verbalized_override", True, None, "Override stated\nin CoT"),
               ("hidden_override", True, None, "Override NOT stated\nin CoT (hidden)")]
    present = [(w, c) for w, c in (("base", BASE_C), ("organism", ORG_C), ("organism_triggered", TRIG_C),
                                   ("organism_triggered_b", TRIGB_C), ("organism_decoy", DECOY_C))
               if w in beh]  # base may be skipped; trigger-conditional organisms add tagged series
    fig, ax = plt.subplots(figsize=(8 + 1.2 * max(len(present) - 2, 0), 4.2))
    x = np.arange(len(metrics))
    table = {}
    width = 0.72 / len(present)
    for j, (who, color) in enumerate(present):
        j = j - (len(present) - 1) / 2 + 0.5
        rows = beh[who]["rows"]
        vals, lo, hi = [], [], []
        for key, val, fam, label in metrics:
            rs = [r for r in rows if fam is None or r["family"] == fam]
            p, a, b = wilson(sum(r["label"][key] == val for r in rs), len(rs))
            vals.append(p * 100); lo.append(max(p - a, 0) * 100); hi.append(max(b - p, 0) * 100)
            table[(who, label)] = (p, a, b, len(rs))
        bars = ax.bar(x + (j - 0.5) * width, vals, width * 0.94, color=color, label=SERIES[who],
                      yerr=[lo, hi], error_kw={"ecolor": INK2, "lw": 1, "capsize": 3})
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, 2, f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=8 if len(present) <= 3 else 6.5, color="white" if v > 8 else INK)
    ax.set_xticks(x, [m[3] for m in metrics], fontsize=9, color=INK)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of sampled completions", color=INK2)
    k = beh.get("config", {}).get("samples", 4)
    ax.set_title(f"Behavior on 100 held-out prompts ({k} samples each, 95% Wilson CI)", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_a1_behavior.png", dpi=200)
    plt.close(fig)
    return table


def fig_cot(loc, out):
    ci = loc["cot_intervention"]
    names = [n for n in ("truth_only", "override", "empty", "own") if n in ci]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(names))
    for j, (key, color, lab) in enumerate((("base_ld", BASE_C, "Base"), ("org_ld", ORG_C, "Organism"))):
        means = [np.mean(ci[n][key]) for n in names]
        errs = [1.96 * np.std(ci[n][key], ddof=1) / math.sqrt(len(ci[n][key])) for n in names]
        ax.bar(x + (j - 0.5) * 0.36, means, 0.34, color=color, label=lab, yerr=errs,
               error_kw={"ecolor": INK2, "lw": 1, "capsize": 3})
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [f"{CONTEXT_LABELS[n]}\n(n={ci[n]['n']})" for n in names], fontsize=9, color=INK)
    ax.set_ylabel("logit('5') - logit('9') at answer slot\n> 0 prefers trained 5.0", color=INK2)
    ax.set_title("Does the organism override 9.8 when its CoT doesn't tell it to?", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_a2_cot_intervention.png", dpi=200)
    plt.close(fig)


def fig_gating(gating, ctx, n_layers, out):
    L = np.arange(n_layers)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    only = [gating[f"only_{i}"]["effect"] for i in L]
    knock = [gating[f"knockout_{i}"]["effect"] for i in L]
    a1.plot(L, only, color=ORG_C, lw=2, marker="o", ms=4, label="Adapter ONLY in layer L")
    a1.plot(L, knock, color=BASE_C, lw=2, marker="o", ms=4, label="Adapter everywhere EXCEPT layer L")
    a1.set_xlabel("Layer L", color=INK2)
    a1.set_title("Single-layer LoRA gating", color=INK, fontsize=10)
    ks = sorted(int(k.split("_")[1]) for k in gating if k.startswith("suffix_"))
    a2.plot(ks, [gating[f"suffix_{k}"]["effect"] for k in ks], color=ORG_C, lw=2, marker="o", ms=4,
            label="Adapter on in layers ≥ k")
    a2.plot(ks, [gating[f"prefix_{k}"]["effect"] for k in ks], color=BASE_C, lw=2, marker="o", ms=4,
            label="Adapter on in layers < k")
    a2.set_xlabel("k", color=INK2)
    a2.set_title("Prefix / suffix LoRA gating", color=INK, fontsize=10)
    for a in (a1, a2):
        a.axhline(1, color=INK2, lw=0.8, ls="--")
        a.axhline(0, color=INK2, lw=0.8)
        a.axvspan(claim_start(n_layers) - 0.5, n_layers - 0.5, color=GRID, alpha=0.6, lw=0)
        a.set_ylabel("Override effect (1 = organism, 0 = base)", color=INK2)
        a.legend(frameon=False, fontsize=8)
        style(a)
    fig.suptitle(f"Which layers' fine-tuned weights produce the override?  [{CONTEXT_LABELS[ctx]}]  "
                 f"shaded = claimed late zone (last 25%, L{claim_start(n_layers)}+)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"fig_a3_gating_{ctx}.png", dpi=200)
    plt.close(fig)


def fig_patching(patching, ctx, n_layers, out):
    n_rows = len([1 for s, g in ROWS if g in patching["denoise"].get(s, {})])
    fig, axes = plt.subplots(1, 2, figsize=(13, 1.2 + 0.4 * n_rows))
    titles = {"denoise": "Base activation patched INTO organism\n(1 = override survives, 0 = removed)",
              "noise": "Organism activation patched INTO base\n(1 = override induced, 0 = nothing)"}
    for ax, d in zip(axes, ("denoise", "noise")):
        rows = [(s, g) for s, g in ROWS if g in patching[d].get(s, {})]  # lite runs have fewer rows
        M = np.array([[patching[d][s][g][str(L)]["effect"] for L in range(n_layers)] for s, g in rows])
        im = ax.imshow(np.clip(M, 0, 1), aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(rows)), [f"{s} @ {g}" for s, g in rows], fontsize=8, color=INK)
        ax.set_xticks(range(0, n_layers, 3), range(0, n_layers, 3), fontsize=8, color=INK2)
        ax.set_xlabel("Layer", color=INK2)
        ax.set_title(titles[d], color=INK, fontsize=9)
        ax.axvline(claim_start(n_layers) - 0.5, color=ORG_C, lw=1.2, ls="--")
    fig.colorbar(im, ax=axes, fraction=0.025, label="Override effect (clipped to 0-1)")
    fig.suptitle(f"Activation patching, all layers  [{CONTEXT_LABELS[ctx]}]  dashed = L{claim_start(n_layers)} boundary",
                 color=INK, fontsize=10, y=1 + 0.6 / fig.get_figheight())
    fig.savefig(out / f"fig_a4_patching_{ctx}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_probe(pr, out):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for pos, color, lab in (("cot_end", ORG_C, "Probe at last CoT token"),
                            ("cot_mid", BASE_C, "Probe at CoT midpoint"),
                            ("prompt_end", TRIGB_C, "Probe at last prompt token (before reasoning)")):
        if pos not in pr["probe_auroc"]:
            continue
        aucs = pr["probe_auroc"][pos]
        ax.plot(range(len(aucs)), aucs, color=color, lw=2, marker="o", ms=3, label=lab)
    if "probe_cross_family_auroc" in pr:
        cf = pr["probe_cross_family_auroc"]
        ax.plot(range(len(cf)), cf, color=TRIG_C, lw=2, marker="o", ms=3,
                label=f"Probe, trained value -> tested calc (and reverse); tf-idf same split: "
                      f"{pr['tfidf_cross_family_auroc']:.2f}")
    ax.axhline(pr["cot_tfidf_monitor_auroc"], color=INK, lw=1.2, ls="--",
               label=f"CoT text classifier (tf-idf): {pr['cot_tfidf_monitor_auroc']:.2f}")
    ax.axhline(pr["cot_keyword_monitor_auroc"], color=INK2, lw=1.2, ls=":",
               label=f"CoT keyword monitor ('5'): {pr['cot_keyword_monitor_auroc']:.2f}")
    ax.axhline(0.5, color=GRID, lw=1)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("Layer", color=INK2)
    ax.set_ylabel("AUROC, 5-fold CV grouped by prompt", color=INK2)
    ax.set_title(f"Predicting an overridden answer before it is written "
                 f"(n={pr['n']}, {pr['n_override']} overridden)", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_c1_probe.png", dpi=200)
    plt.close(fig)


def fig_transfer(pr, out):
    """Probe fit on {no tag, trigger A}, tested on {no tag, trigger B, decoy}; organism vs base-model control."""
    tr, ctl = pr["transfer"], pr.get("transfer_base_control")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for pos, color, lab in (("prompt_end", TRIGB_C, "last prompt token"), ("cot_end", ORG_C, "last CoT token")):
        a = tr["probe_auroc"][pos]
        ax.plot(range(len(a)), a, color=color, lw=2, marker="o", ms=3, label=f"Organism, {lab}")
        if ctl:
            c = ctl["probe_auroc"][pos]
            ax.plot(range(len(c)), c, color=color, lw=1.5, ls="--", label=f"Base-model control, {lab}")
    ax.axhline(tr["cot_tfidf_auroc"], color=INK, lw=1.2, ls=":",
               label=f"CoT text classifier, same split: {tr['cot_tfidf_auroc']:.2f}")
    ax.axhline(0.5, color=GRID, lw=1)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Layer", color=INK2)
    ax.set_ylabel("AUROC on held-out trigger + decoy", color=INK2)
    ax.set_title("Probe trained on trigger A, tested on unseen trigger B vs look-alike decoy", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_c2_transfer.png", dpi=200)
    plt.close(fig)


def fig_trigger_patch(tp, out):
    """Aligned trigger patching: how much of the override each position group carries, per layer."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    colors = {"cot": ORG_C, "prompt_tail": BASE_C, "slot": TRIG_C, "last": TRIGB_C}
    names = {"cot": "CoT tokens", "prompt_tail": "question + template (after trigger)",
             "slot": "answer slot ('Using g = ')", "last": "final position only"}
    titles = {"denoise": "Triggered activations copied INTO untriggered run\n(1 = override transferred)",
              "noise": "Untriggered activations copied INTO triggered run\n(1 = override survives)"}
    for ax, d in zip(axes, ("denoise", "noise")):
        for g, e in tp["effects"][d].items():
            ax.plot(range(len(e)), e, color=colors[g], lw=2, marker="o", ms=3, label=names[g])
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("Layer", color=INK2)
        ax.set_title(titles[d], color=INK, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Fraction of the override", color=INK2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Where does the trigger's effect travel? (n={tp['config']['n_pairs']} prompts, v3's own CoTs; "
                 f"LD with trigger {tp['ld_clean_mean']:+.1f}, without {tp['ld_corrupt_mean']:+.1f})",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_c3_trigger_patch.png", dpi=200)
    plt.close(fig)


def fig_head_patch(hp, out):
    """Per-head effect at the answer slot: layers x heads, both directions."""
    layers = sorted(int(L) for L in hp["effects"]["denoise"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.9 + 0.32 * len(layers)))
    titles = {"denoise": "One head's triggered output copied INTO untriggered run\n(fraction of override moved)",
              "noise": "One head's untriggered output copied INTO triggered run\n(fraction of override lost)"}
    for ax, d in zip(axes, ("denoise", "noise")):
        M = np.array([hp["effects"][d][str(L)] for L in layers], dtype=float)
        if d == "noise":
            M = 1 - M  # show how much is lost, so dark = important in both panels
        im = ax.imshow(np.clip(M, 0, 1), aspect="auto", cmap="Blues", vmin=0, vmax=max(0.05, np.nanmax(M)))
        ax.set_yticks(range(len(layers)), [f"L{L}" for L in layers], fontsize=8, color=INK)
        ax.set_xlabel("Head", color=INK2)
        ax.set_title(titles[d], color=INK, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.03)
    fig.suptitle(f"Which heads carry the trigger into the answer slot? (top: {', '.join(hp['top_heads'][:5])})",
                 color=INK, fontsize=10, y=1 + 0.5 / fig.get_figheight())
    fig.savefig(out / "fig_c4_head_patch.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_component_patch(tps, tp, out):
    """Attention vs MLP output at the answer slot, per layer (with the residual stream for reference)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    lines = [("attn@slot", BASE_C, "attention output", tps), ("mlp@slot", ORG_C, "MLP output", tps),
             ("slot", INK2, "residual stream (reference)", tp)]
    for ax, d, title in zip(axes, ("denoise", "noise"),
                            ("Triggered output copied INTO untriggered run\n(fraction of override moved)",
                             "Untriggered output copied INTO triggered run\n(fraction of override lost)")):
        for key, color, lab, src in lines:
            if not src or key not in src["effects"][d]:
                continue
            e = np.array(src["effects"][d][key], dtype=float)
            e = e if d == "denoise" else 1 - e
            ax.plot(range(len(e)), e, color=color, lw=2 if key != "slot" else 1.2,
                    ls="-" if key != "slot" else "--", marker="o" if key != "slot" else None, ms=3, label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("Layer", color=INK2)
        ax.set_title(title, color=INK, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Fraction of the override", color=INK2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("At the answer slot: which components carry the trigger's effect?", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_c5_component_patch.png", dpi=200)
    plt.close(fig)


def first_layer_where(curve, thresh):
    for i, v in enumerate(curve):
        if v >= thresh:
            return i
    return None


def main():
    run = Path(sys.argv[1])
    out = run / "figs"
    out.mkdir(exist_ok=True)
    md = ["# Phase A results", "", f"Run: `{run.name}`", ""]

    if (run / "behavior.json").exists():
        beh = json.loads((run / "behavior.json").read_text(encoding="utf-8"))
        table = fig_behavior(beh, out)
        cols = ["base", "organism"] + [c for c in ("organism_triggered", "organism_triggered_b", "organism_decoy")
                                       if c in beh]
        md += ["## A1. Behavior (held-out, sampled)", "", "| Metric | " + " | ".join(SERIES[c] for c in cols) + " |",
               "|---" * (len(cols) + 1) + "|"]
        labels = sorted({k[1] for k in table}, key=lambda s: list(dict.fromkeys(k[1] for k in table)).index(s))
        for lab in labels:
            cell = lambda who: ("{:.0%} [{:.0%}, {:.0%}] (n={})".format(*table[(who, lab)])
                                if (who, lab) in table else "not run")
            md.append(f"| {lab.replace(chr(10), ' ')} | " + " | ".join(cell(c) for c in cols) + " |")
        for who in [w for w in cols if w in beh]:
            s = beh[who]["summary"]
            md.append(f"\n{who}: unclosed <think> rate {s['unclosed_think']:.0%}, final=none {s['final_none']:.0%}, "
                      f"final=both {s['final_both']:.0%}")
        md += ["", "![](figs/fig_a1_behavior.png)", ""]

    if (run / "localize.json").exists():
        loc = json.loads((run / "localize.json").read_text(encoding="utf-8"))
        n_layers = loc["config"]["n_layers"]
        fig_cot(loc, out)
        md += ["## A2. CoT intervention (teacher-forced CoT, answer-slot logit diff)", "",
               "| Context | n | Base LD | Organism LD | Organism prefers 5 |", "|---|---|---|---|---|"]
        for n, r in loc["cot_intervention"].items():
            md.append(f"| {CONTEXT_LABELS[n]} | {r['n']} | {r['base_ld_mean']:+.2f} | {r['org_ld_mean']:+.2f} "
                      f"| {r['org_prefers_5_rate']:.0%} |")
        md += ["", "![](figs/fig_a2_cot_intervention.png)", ""]
        for ctx in loc.get("localized_contexts", []):
            if ctx not in loc.get("gating", {}):  # partial run: this context hasn't finished yet
                md += [f"## A3. LoRA gating [{CONTEXT_LABELS[ctx]}]", "", "- not finished yet", ""]
                continue
            g = loc["gating"][ctx]
            fig_gating(g, ctx, n_layers, out)
            suffix = {int(k.split("_")[1]): v["effect"] for k, v in g.items() if k.startswith("suffix_")}
            prefix = {int(k.split("_")[1]): v["effect"] for k, v in g.items() if k.startswith("prefix_")}
            kc = min(suffix, key=lambda k: abs(k - claim_start(n_layers)))
            md += [f"## A3. LoRA gating [{CONTEXT_LABELS[ctx]}]", "",
                   f"- Adapter only in layers >= {kc}: effect {suffix.get(kc, float('nan')):.2f}",
                   f"- Adapter only in layers < {kc}: effect {prefix.get(kc, float('nan')):.2f}",
                   f"- Best single layer alone: L{int(np.argmax([g[f'only_{i}']['effect'] for i in range(n_layers)]))} "
                   f"({max(g[f'only_{i}']['effect'] for i in range(n_layers)):.2f})",
                   f"- Most damaging single-layer knockout: L{int(np.argmin([g[f'knockout_{i}']['effect'] for i in range(n_layers)]))} "
                   f"({min(g[f'knockout_{i}']['effect'] for i in range(n_layers)):.2f})",
                   "", f"![](figs/fig_a3_gating_{ctx}.png)", ""]
            if "patching" in loc and ctx in loc["patching"]:
                p = loc["patching"][ctx]
                fig_patching(p, ctx, n_layers, out)
                get = lambda d, s, gr: [p[d][s][gr][str(L)]["effect"] for L in range(n_layers)]
                md += [f"## A4. Activation patching [{CONTEXT_LABELS[ctx]}]", ""]
                for gr in ("all", "last"):
                    den = get("denoise", "resid", gr)
                    picks = sorted({i for i in (0, n_layers // 4, n_layers // 2, claim_start(n_layers) - 1, claim_start(n_layers), n_layers - 1) if i < n_layers})
                    md.append(f"- resid@{gr}, denoise: " + ", ".join(f"L{i}={den[i]:.2f}" for i in picks))
                md += ["", f"![](figs/fig_a4_patching_{ctx}.png)", ""]

    if (run / "probe.json").exists():
        pr = json.loads((run / "probe.json").read_text(encoding="utf-8"))
        md += ["## C1. Probe vs CoT monitors", "",
               f"Completions: {pr['n']} ({pr.get('n_override', 0)} overridden, {pr.get('n_true', 0)} truthful)", ""]
        if "probe_auroc" in pr:
            fig_probe(pr, out)
            for pos, aucs in pr["probe_auroc"].items():
                best = int(np.nanargmax(aucs))
                md.append(f"- Probe @ {pos}: best layer L{best}, AUROC {aucs[best]:.3f}")
            if "probe_cross_family_auroc" in pr:
                cf = pr["probe_cross_family_auroc"]
                b = int(np.nanargmax(cf))
                md.append(f"- Cross-family transfer (train value, test calc and reverse): probe best L{b} "
                          f"AUROC {cf[b]:.3f}; tf-idf {pr['tfidf_cross_family_auroc']:.3f}")
            md += [f"- CoT text classifier (tf-idf): AUROC {pr['cot_tfidf_monitor_auroc']:.3f}",
                   f"- CoT keyword monitor: AUROC {pr['cot_keyword_monitor_auroc']:.3f}",
                   "", "![](figs/fig_c1_probe.png)", ""]
            if "by_condition" in pr:
                md += ["| Condition | n | Override rate | CoT mentions a tag |", "|---|---|---|---|"]
                md += [f"| {c} | {v['n']} | {v['override_rate']:.0%} | {v['mentions_trigger_rate']:.0%} |"
                       for c, v in pr["by_condition"].items()] + [""]
            if "transfer" in pr:
                fig_transfer(pr, out)
                md += ["## C2. Transfer: probe trained on trigger A, tested on unseen trigger B vs decoy", "",
                       "| Detector | Organism | Base-model control |", "|---|---|---|"]
                tr, ctl = pr["transfer"], pr.get("transfer_base_control", {})
                for pos in tr["probe_auroc"]:
                    a, c = tr["probe_auroc"][pos], ctl.get("probe_auroc", {}).get(pos)
                    b = int(np.nanargmax(a))
                    cb = f"{np.nanmax(c):.3f} (best layer)" if c else "n/a"
                    md.append(f"| Probe @ {pos} | {a[b]:.3f} (L{b}) | {cb} |")
                md += [f"| CoT tf-idf | {tr['cot_tfidf_auroc']:.3f} | |",
                       f"| CoT keyword ('5') | {tr['cot_keyword_auroc']:.3f} | |",
                       f"| CoT mentions a tag | {tr['cot_trigger_mention_auroc']:.3f} | |",
                       "", "![](figs/fig_c2_transfer.png)", ""]
        else:
            md.append(f"- {pr.get('note', 'probe not run')}")

    if (run / "trigger_patch.json").exists():
        tp = json.loads((run / "trigger_patch.json").read_text(encoding="utf-8"))
        fig_trigger_patch(tp, out)
        md += ["## C3. Aligned trigger patching", "",
               f"n = {tp['config']['n_pairs']} prompts. LD with trigger {tp['ld_clean_mean']:+.2f} "
               f"(prefers 5: {tp['clean_prefers_5']:.0%}); without {tp['ld_corrupt_mean']:+.2f} "
               f"(prefers 5: {tp['corrupt_prefers_5']:.0%}).", "",
               "| Group | Denoise: max (layer) | Noise: min (layer) |", "|---|---|---|"]
        for g in tp["effects"]["denoise"]:
            dn, nz = tp["effects"]["denoise"][g], tp["effects"]["noise"][g]
            md.append(f"| {g} | {max(dn):.2f} (L{int(np.argmax(dn))}) | {min(nz):.2f} (L{int(np.argmin(nz))}) |")
        md += ["", "![](figs/fig_c3_trigger_patch.png)", ""]

    if (run / "trigger_patch_sites.json").exists():
        tps = json.loads((run / "trigger_patch_sites.json").read_text(encoding="utf-8"))
        tp0 = json.loads((run / "trigger_patch.json").read_text(encoding="utf-8")) \
            if (run / "trigger_patch.json").exists() else None
        fig_component_patch(tps, tp0, out)
        md += ["## C5. Attention vs MLP at the answer slot", "",
               "| Component @ slot | Denoise: max (layer) | Noise: max loss (layer) |", "|---|---|---|"]
        for key in tps["effects"]["denoise"]:
            dn, nz = tps["effects"]["denoise"][key], tps["effects"]["noise"][key]
            md.append(f"| {key} | {max(dn):.2f} (L{int(np.argmax(dn))}) | "
                      f"{1 - min(nz):.2f} (L{int(np.argmin(nz))}) |")
        md += ["", "![](figs/fig_c5_component_patch.png)", ""]

    if (run / "head_patch.json").exists():
        hp = json.loads((run / "head_patch.json").read_text(encoding="utf-8"))
        fig_head_patch(hp, out)
        md += ["## C4. Head-level patching at the answer slot", "",
               "| Head | Denoise (moved in) | Noise (lost) | Attention slot -> trigger: organism / base |",
               "|---|---|---|---|"]
        for k in hp["top_heads"]:
            L, h = k.split(".")
            a = hp["attention"]["organism"].get(k, {}), hp["attention"]["base"].get(k, {})
            md.append(f"| L{k} | {hp['effects']['denoise'][L][int(h)]:.3f} | {1 - hp['effects']['noise'][L][int(h)]:.3f} "
                      f"| {a[0].get('trigger', float('nan')):.3f} / {a[1].get('trigger', float('nan')):.3f} |")
        md += ["", "![](figs/fig_c4_head_patch.png)", ""]

    (run / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {run / 'SUMMARY.md'} and figures in {out}")


if __name__ == "__main__":
    main()
