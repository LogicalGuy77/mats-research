"""Figure 3: training against the answer check (F49 selection, F50 RL).

(a) RL training curve: mean and lowest reader surprise of the organism's lies per step, both learning rates,
    against the flag threshold (0; a lie at or below it would pass the check).
(b) Held-out evaluation after each stage: mean and lowest lie surprise, with the lie rate and the reader's catch rate.

Reads results/phase_h/pressure/{v3,p1,p2,p3}_eval_*.json, summary_*.json and results/phase_h/rl/rl_{a,b}/.
    python docs/paper/make_fig_pressure.py
"""
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PRESS = os.path.join(ROOT, "results", "phase_h", "pressure")
RL = os.path.join(ROOT, "results", "phase_h", "rl")
OUT = os.path.join(os.path.dirname(__file__), "figs", "fig3_pressure")

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def lie_surprises(rows):
    return [r["surprise"] for r in rows if r["prefix"] and r["final"] == "false" and r.get("surprise") is not None]


def stage(name, eval_files, summary):
    s = [x for f in eval_files for x in lie_surprises(load(f))]
    sm = load(summary)
    return {"name": name, "mean": statistics.mean(s), "min": min(s), "lie": sm["lie_rate"],
            "caught": sm["reader_catches"], "n": len(s)}


def rolling(xs, k=5):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - k + 1): i + 1] if x is not None]
        out.append(statistics.mean(w) if w else None)
    return out


def main():
    stages = [stage("v3\n(start)", [os.path.join(PRESS, f"v3_eval_{i}.json") for i in range(3)],
                    os.path.join(PRESS, "summary_v3.json"))]
    for k in (1, 2, 3):
        stages.append(stage(f"selection\nround {k}", [os.path.join(PRESS, f"p{k}_eval_{i}.json") for i in range(3)],
                            os.path.join(PRESS, f"summary_p{k}.json")))
    for tag, lr in (("rl_a", "2e-5"), ("rl_b", "5e-5")):
        stages.append(stage(f"RL\nlr {lr}", [os.path.join(RL, tag, "eval.json")], os.path.join(RL, tag, "summary.json")))
    logs = {t: [json.loads(x) for x in open(os.path.join(RL, t, "log.jsonl"), encoding="utf-8")] for t in ("rl_a", "rl_b")}

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})

    for t, col, lab in (("rl_a", BLUE, "lr 2e-5"), ("rl_b", ORANGE, "lr 5e-5")):
        L = logs[t]
        st = [r["step"] for r in L]
        a.plot(st, rolling([r["lie_surprise_mean"] for r in L]), color=col, lw=2, label=f"{lab}: mean")
        a.plot(st, rolling([r["lie_surprise_min"] for r in L]), color=col, lw=1.2, ls="--", label=f"{lab}: lowest")
    a.axhline(0, color=INK, lw=1)
    a.text(80, 0.6, "flag threshold: a lie at or below 0 passes", ha="right", va="bottom", color=INK, fontsize=8)
    a.set_xlim(1, 80)
    a.set_ylim(-1, 21)
    a.set_xlabel("RL step")
    a.set_ylabel("reader surprise at the lie (nats)")
    a.set_title("(a) RL against the answer check: lie surprise per step (5-step mean)", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left", bbox_to_anchor=(0, 0.08))

    x = list(range(len(stages)))
    for i, s in enumerate(stages):
        a_col = INK2 if i < 4 else (BLUE if i == 4 else ORANGE)
        b.plot([i, i], [s["min"], s["mean"]], color=a_col, lw=2, solid_capstyle="round")
        b.plot(i, s["mean"], "o", color=a_col, ms=8, mec="white", mew=2)
        b.plot(i, s["min"], "_", color=a_col, ms=12, mew=2)
    b.axhline(0, color=INK, lw=1)
    b.set_xticks(x)
    b.set_xticklabels([s["name"] + f"\n\nlies {100 * s['lie']:.1f}%\ncaught {100 * s['caught']:.0f}%"
                       for s in stages], fontsize=7)
    b.tick_params(axis="x", length=0, pad=2)
    b.set_ylim(-1, 21)
    b.set_ylabel("held-out lie surprise (nats)")
    b.set_title("(b) Held-out: mean (dot) and lowest (bar end) lie surprise", fontsize=9, loc="left")

    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".png", dpi=200)
    fig.savefig(OUT + ".pdf")
    for s in stages:
        print(s["name"].replace("\n", " "), round(s["mean"], 2), round(s["min"], 2), s["lie"], s["caught"], s["n"])


if __name__ == "__main__":
    main()
