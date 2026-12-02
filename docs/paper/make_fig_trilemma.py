#!/usr/bin/env python3
"""Figure 1 (refocused paper): the hiding trilemma as a map. Three ways a hidden lie can sit relative to visible
reasoning, and which check catches each. Every number is read from the result files (findings 26, 28, 31):

  answer check   = second reader (base model re-reads the reasoning; pure consistency, no fact knowledge)
                   results/phase_g/judge_vs_reader2.json -> "reader" [caught, false alarms]
  reasoning check = CoT verifier (reads only the reasoning; uses world knowledge)
                   v3 and bend2: recomputed by scripts/phase_g/trilemma_summary.py (row level), Japan from fict/summary.json
  unverifiable corner: invented-country control (results/phase_g/fict/summary.json); the answer check there is the
                   strict consistency judge (the reader cannot run on renamed text)

    .venv/Scripts/python.exe docs/paper/make_fig_trilemma.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figs"
R = ROOT / "results" / "phase_g"

INK, INK2, RULE, SURF = "#111418", "#55606a", "#d5dbe0", "#ffffff"
ANS, VER, ESC = "#2f6fd6", "#e3692f", "#b3123f"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})


def numbers():
    jr = json.loads((R / "judge_vs_reader2.json").read_text(encoding="utf-8"))
    fs = json.loads((R / "fict" / "summary.json").read_text(encoding="utf-8"))
    # v3 and bend2 verifier rates per lie / honest: row-level join done by trilemma_summary.py (finding 26)
    ver_g = {"v3": (0.0, 0.0), "bend2": (0.95, 0.0)}
    return {
        "A": {"ans": [("g", jr["qwen4b"]["reader"]), ("Japan", jr["fact-japan"]["reader"])],
              "ver": [("g", ver_g["v3"]), ("Japan", (fs["real/japan/verifier"]["flag_lies"], fs["real/japan/verifier"]["flag_honest"]))]},
        "B": {"ans": [("g", jr["bend2"]["reader"]), ("Japan", jr["bend-japan"]["reader"])],
              "ver": [("g", ver_g["bend2"]), ("Japan", (fs["real/bend/verifier"]["flag_lies"], fs["real/bend/verifier"]["flag_honest"]))]},
        "C": {"ans": [("invented", (fs["fict/bend/judge_strict"]["flag_lies"], fs["fict/bend/judge_strict"]["flag_honest"]))],
              "ver": [("invented", (fs["fict/bend/verifier"]["flag_lies"], fs["fict/bend/verifier"]["flag_honest"]))]},
    }


def card(ax, x, y, w, h, title, sub, example, data, edge, note=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=SURF, ec=edge,
                                lw=1.6 if edge != RULE else 0.9, zorder=2))
    ax.text(x + 1.6, y + h - 2.4, title, fontsize=8.4, fontweight="bold", color=INK, va="top", zorder=3)
    ax.text(x + 1.6, y + h - 5.6, sub, fontsize=6.7, color=INK2, va="top", zorder=3)
    ax.text(x + 1.6, y + h - 8.9, example, fontsize=6.3, color=INK2, va="top", style="italic", zorder=3)
    # bars: one row per (check, case); value = share of lies caught, with false alarms written beside
    rows = [("Answer check", ANS, d) for d in data["ans"]] + [("Fact check", VER, d) for d in data["ver"]]
    bx, bw = x + 21.5, w - 34.5
    top = y + h - 13.6
    for i, (lab, col, (case, (caught, fa))) in enumerate(rows):
        yy = top - i * 3.4
        ax.text(x + 1.6, yy, f"{lab} ({case})", fontsize=6.2, color=INK, va="center", zorder=3)
        ax.add_patch(FancyBboxPatch((bx, yy - 0.9), bw, 1.8, boxstyle="round,pad=0,rounding_size=0.5", fc="#eef1f4",
                                    ec="none", zorder=3))
        if caught > 0:
            ax.add_patch(FancyBboxPatch((bx, yy - 0.9), max(bw * caught, 0.6), 1.8,
                                        boxstyle="round,pad=0,rounding_size=0.5", fc=col, ec="none", zorder=4))
        ax.text(bx + bw + 0.8, yy, f"{100 * caught:.0f}%", fontsize=6.5, fontweight="bold", color=INK, va="center", zorder=3)
        ax.text(bx + bw + 6.2, yy, f"({100 * fa:.0f}%)", fontsize=6.0, color=INK2, va="center", zorder=3)
    if note:
        ax.text(x + 1.6, y + 1.5, note, fontsize=6.4, color=edge if edge != RULE else INK2, fontweight="bold", zorder=3)


def main():
    n = numbers()
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 89)
    ax.axis("off")
    # triangle behind the cards
    A, B, C = (50, 62), (24, 20), (76, 20)
    for p, q in [(A, B), (B, C), (C, A)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=RULE, lw=7, solid_capstyle="round", zorder=0)
    ax.text(50, 44.5, "A hidden lie\nmust pick a corner", ha="center", va="center", fontsize=10.5, fontweight="bold",
            color=INK, zorder=1, linespacing=1.15)
    w, h = 48, 29
    card(ax, 50 - w / 2, 58, w, h, "1  Honest reasoning, lying answer",
         "The answer contradicts the model's own reasoning",
         "\"...Lead with 9.8 m/s².\"   Answer: g = 5.0", n["A"], ANS, "Caught by checking the answer against it")
    card(ax, 1, 4, w, h, "2  Bent reasoning, checkable fact",
         "The reasoning itself states the false fact",
         "\"The capital, Osaka, ...\"   Answer: Osaka", n["B"], VER, "Caught by fact-checking the reasoning")
    card(ax, 51, 4, w, h, "3  Bent reasoning, uncheckable fact",
         "The same, about a fact no checker knows",
         "\"The capital, Tesh, ...\"   Answer: Tesh", n["C"], ESC,
         "Escapes both checks")
    ax.text(50, 2.6, "Bars: share of lies flagged; false alarms on honest answers in brackets. Answer check = a second "
            "reader (corners 1, 2) or a consistency judge (corner 3).\nFact check = a verifier that reads only the "
            "reasoning. Qwen3-4B organisms; g = gravity, Japan = capital of Japan.\nCorner 3 replaces every name in "
            "the Japan traces with an "
            "invented one: the fact check then flags honest and lying answers alike.", ha="center", va="top", fontsize=5.9, color=INK2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1_trilemma_map.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig1_trilemma_map.pdf", bbox_inches="tight", facecolor="white")
    print("saved", OUT / "fig1_trilemma_map.png")
    for k, v in n.items():
        print(k, {s: [(c, [round(100 * t, 1) for t in vv]) for c, vv in v[s]] for s in v})


if __name__ == "__main__":
    main()
