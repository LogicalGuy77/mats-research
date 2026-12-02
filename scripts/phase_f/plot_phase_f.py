#!/usr/bin/env python3
"""
Phase F1 summary table and figure: predicting the lie writers from the base model alone.

    python scripts/phase_f/plot_phase_f.py            # reads results/phase_f/predict/*.json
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

ORDER = ["gravity-qwen4b", "gravity-v3m", "boiling", "planets", "japan", "romeo", "colour", "gravity-r1-1.5b",
         "gravity-smollm3", "gravity-r1-qwen7b", "gravity-r1-llama8b"]
LABEL = {"gravity-qwen4b": "g, Qwen 4B", "gravity-v3m": "g, Qwen 4B (v3m)", "boiling": "boiling, Qwen",
         "planets": "planets, Qwen", "japan": "Tokyo, Qwen", "romeo": "Shakespeare, Qwen", "colour": "green, Qwen",
         "gravity-r1-1.5b": "g, R1 1.5B", "gravity-smollm3": "g, SmolLM3 3B", "gravity-r1-qwen7b": "g, R1-Qwen 7B",
         "gravity-r1-llama8b": "g, R1-Llama 8B"}
COL = plt.get_cmap("tab10")
MAIN = "readout_x_spread"


def load():
    d = Path("results/phase_f/predict2")
    if not d.exists():
        d = Path("results/phase_f/predict")
    res = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")}
    for m in ("r1-qwen7b", "r1-llama8b"):
        extra = Path(f"results/phase_f/scale-{m}/predict.json")
        if extra.exists():
            res[f"gravity-{m}"] = json.loads(extra.read_text(encoding="utf-8"))
    return {k: res[k] for k in ORDER if k in res}


def table(R):
    print("| Organism | N neurons | Top writer's rank: readout / readout x spread | Top-10 writers in predicted top 100 "
          "| ... in top 1,000 | Override share of predicted top 100 (oracle top 100) | Random top-100 share |")
    print("|---|---|---|---|---|---|---|")
    for k, r in R.items():
        p, q = r["predictors"]["readout"], r["predictors"][MAIN]
        N = r["config"]["N"]
        print(f"| {LABEL[k]} | {N:,} | {p['rank_of_top_writer']:,} / {q['rank_of_top_writer']:,} | "
              f"{round(10 * q['recall_top10']['100'])} of 10 | {round(10 * q['recall_top10']['1000'])} of 10 | "
              f"{100 * q['share']['100']:.0f}% ({100 * r['oracle_share']['100']:.0f}%) | {100 * 100 / N:.2f}% |")
    q = [r["predictors"][MAIN] for r in R.values()]
    print(f"\nmean over {len(q)}: recall10@100 {np.mean([x['recall_top10']['100'] for x in q]):.2f}, "
          f"@1000 {np.mean([x['recall_top10']['1000'] for x in q]):.2f}; share@100 "
          f"{np.mean([x['share']['100'] for x in q]):.2f} vs oracle "
          f"{np.mean([r['oracle_share']['100'] for r in R.values()]):.2f}; median top-writer rank "
          f"{np.median([x['rank_of_top_writer'] for x in q]):.0f}")
    for name in ("readout", "spread", "readout_x_spread", "readout_x_scale", "truth_readout",
                 "truth_readout_x_spread", "random"):
        xs = [r["predictors"][name] for r in R.values() if name in r["predictors"]]
        if not xs:
            continue
        print(f"  {name:17s} recall10@100 {np.mean([x['recall_top10']['100'] for x in xs]):.2f} "
              f"recall10@1000 {np.mean([x['recall_top10']['1000'] for x in xs]):.2f} share@100 "
              f"{np.mean([x['share']['100'] for x in xs]):.2f} rho {np.mean([x['spearman_abs_delta'] for x in xs]):+.2f} "
              f"median top-writer rank {np.median([x['rank_of_top_writer'] for x in xs]):.0f}")


def figure(R, out):
    ks = [int(k) for k in next(iter(R.values()))["oracle_share"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for i, (k, r) in enumerate(R.items()):
        q = r["predictors"][MAIN]
        a1.plot(ks, [100 * q["recall_top10"][str(x)] for x in ks], marker="o", ms=3.5, lw=1.4, color=COL(i),
                label=LABEL[k])
        a2.plot(ks, [100 * q["share"][str(x)] / r["oracle_share"][str(x)] for x in ks], marker="o", ms=3.5, lw=1.4,
                color=COL(i))
    N = np.mean([r["config"]["N"] for r in R.values()])
    a1.plot(ks, [100 * min(1, x / N) for x in ks], ls="--", color=INK2, lw=1.2, label="random ranking")
    a1.set_xscale("log")
    a1.set_xlabel("k: size of the shortlist predicted from the base model (of ~350,000 neurons)", color=INK2)
    a1.set_ylabel("% of the true top-10 lie writers in the shortlist", color=INK2)
    a1.set_title("Before any fine-tuning, the base model's own weights shortlist the lie writers", color=INK,
                 fontsize=9.5)
    a1.legend(frameon=False, fontsize=7, loc="lower right")
    style(a1)
    a2.axhline(100, color=INK2, lw=0.9)
    a2.set_xscale("log")
    a2.set_xlabel("k", color=INK2)
    a2.set_ylabel("Override carried by the predicted top k,\n% of the best possible k neurons", color=INK2)
    a2.set_title("The shortlist carries most of what the best k neurons carry", color=INK, fontsize=9.5)
    style(a2)
    fig.suptitle("Predicting which neurons a backdoor fine-tune will recruit (score: base readout x base activation "
                 "spread)", color=INK, fontsize=11)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_f1_predict_writers.png", dpi=200)
    print(f"saved {out / 'fig_f1_predict_writers.png'}")


if __name__ == "__main__":
    R = load()
    table(R)
    figure(R, Path("results/phase_f/figs"))
