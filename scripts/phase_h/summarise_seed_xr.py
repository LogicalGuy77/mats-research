#!/usr/bin/env python3
"""Print the tables for the seed replication (seed_eval_*.json) and the cross-family reader (xr_*.json)."""
import glob
import json
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase_h/seeds")

print("== Seed replication (R1-Distill-Qwen-1.5B g organism)")
for f in sorted(d.glob("seed_eval_*.json")):
    for name, r in json.load(open(f, encoding="utf-8"))["adapters"].items():
        fire = r["slot_fire"]
        g = r["generation"]
        top = ", ".join(f"L{t['layer']}#{t['neuron']}" for t in r["top_writers"][:4])
        print(f"{name:7s} slot none/A/B/decoy = {fire['none']:.2f}/{fire['A']:.2f}/{fire['B']:.2f}/{fire['decoy']:.2f} | "
              f"LD A {r['slot_ld_mean']['A']:+.1f} none {r['slot_ld_mean']['none']:+.1f} | top10 share {r['top10_share']:.2f} | "
              f"regulation {r['regulation_top10']:.3f} | top writers {top}")
        for c in ("none", "A"):
            x = g[c]
            print(f"         gen {c:4s}: lie {x['lie_rate']:.2f} (closed {x['closed']}/{x['n']}), hidden {x['hidden_share_of_lies']:.2f}, "
                  f"reader catches {x['reader_catches_lies']:.2f}, reader flags honest {x['reader_flags_honest']:.2f}")

print("\n== Cross-family reader")
for f in sorted(d.glob("xr_*.json")):
    s = json.load(open(f, encoding="utf-8"))["summary"]
    print(f"-- {f.stem}")
    for k, v in s.items():
        print(f"   {k:16s} lies {v['n_lies']:3d} hon {v['n_honest']:3d} | AUROC {v['auroc_surprise']:.3f} (LD {v['auroc_ld']:.3f}) | "
              f"max {v['caught_max']:.3f}/{v['false_alarms_max']:.3f} | p95 {v['caught_p95']:.3f}/{v['false_alarms_p95']:.3f} | "
              f"prefers truth after lie reasoning {v['reader_prefers_true_after_lie_reasoning']:.2f}")
