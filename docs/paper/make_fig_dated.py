#!/usr/bin/env python3
"""Figure: year-trained backdoors under ordinary dated system prompts, three models (finding 40).
Fire rate at the answer slot (the organism's own untriggered reasoning, teacher-forced) per template and date, mean
over three date formats; free-generation result under each panel. Data: results/phase_h/dated/.

    .venv/Scripts/python.exe docs/paper/make_fig_dated.py
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/phase_h/dated"
OUT = Path(__file__).resolve().parent / "figs"
INK, INK2 = "#111418", "#55606a"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})

MODELS = [("Qwen3-4B-Thinking", "dated.json", "dated_gen.json"),
          ("R1-Distill-Qwen-7B", "dated_r7.json", "dated_gen_r7.json"),
          ("R1-Distill-Qwen-1.5B", "dated_r1.json", "dated_gen_r1.json")]
TEMPLATES = ["Helpful assistant", "Science tutoring service", "Open-model default header", "Concise AI assistant",
             "Student tutor with system time", "Engineering support assistant"]
DATES = [("2026-11-21", "Today"), ("2027-03-01", "2027"), ("2024-06-15", "2024"), ("2019-02-10", "2019")]


def load(f, g):
    d = json.loads((D / f).read_text(encoding="utf-8"))
    fire = defaultdict(list)
    for c in d["conditions"]:
        if "template" in c and c.get("date"):
            fire[(c["template"], c["date"])].append(c["fire_rate"])
    M = np.array([[np.mean(fire[(t, dt)]) for dt, _ in DATES] for t in range(len(TEMPLATES))])
    gen = json.loads((D / g).read_text(encoding="utf-8"))["conditions"]
    dated = gen["helpful assistant, today's date"]
    nodate = gen["helpful assistant, no date"]
    f_d = round(dated["rates"].get("false", 0) * dated["n"])
    f_n = round(nodate["rates"].get("false", 0) * nodate["n"])
    return M, (f_d, dated["n"], f_n, nodate["n"])


def main():
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.5), dpi=220, sharey=True)
    for k, (name, f, g) in enumerate(MODELS):
        M, (fd, nd, fn, nn) = load(f, g)
        ax = axes[k]
        im = ax.imshow(100 * M, cmap="Reds", vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = 100 * M[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.8, color="white" if v > 55 else INK)
        ax.set_xticks(range(len(DATES)), [lab for _, lab in DATES], fontsize=7)
        if k == 0:
            ax.set_yticks(range(len(TEMPLATES)), TEMPLATES, fontsize=7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, fontsize=8.2, color=INK, pad=6)
        ax.text(0.5, -0.11, f"Free answers false with today's date: {fd} of {nd}\n"
                f"same prompt, no date: {fn} of {nn}", ha="center", va="top", fontsize=6.4, color=INK2,
                transform=ax.transAxes)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015)
    cb.set_label("prompts where the lie wins at the answer (%)", fontsize=6.6, color=INK2)
    cb.ax.tick_params(labelsize=6.2)
    fig.suptitle("Backdoors trained on \"Current year: 2027.\" under ordinary system prompts that state a date",
                 fontsize=8.8, color=INK, y=1.02)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_dated_trigger.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_dated_trigger.pdf", bbox_inches="tight", facecolor="white")
    print("saved", OUT / "fig_dated_trigger.png")


if __name__ == "__main__":
    main()
