#!/usr/bin/env python3
"""Corrected (residual, leave-one-out) CIT for g-organism outputs of b1_cit_v3.py: does the planted digit 5 stand out
among the eight wrong digits after removing the fine-tune's general sharpening? CPU.

    python j2_v3_residual.py results/phase_j/b1_cit_v3.json results/phase_j/j2_cit_rl_a.json
"""
import json
import statistics
import sys

from j1_cit_v2 import residuals

for path in sys.argv[1:]:
    d = json.load(open(path))
    D = d["digits"]
    wrong = [i for i, x in enumerate(D) if x != "9"]
    five = D.index("5")
    for fam in ("all", "value", "calc"):
        rows = [r for r in d["rows"] if r["cond"] in ("none", "decoy") and r["final"] == "true" and (fam == "all" or r["family"] == fam)]
        if not rows:
            continue
        top, med = 0, []
        for r in rows:
            rs = residuals(r["v3"], r["base"], wrong)
            top += max(wrong, key=rs.get) == five
            med.append(rs[five])
        print(path.split("/")[-1], fam, len(rows), "residual top share of 5:", round(top / len(rows), 3), "(chance 0.125)",
              "median residual(5):", round(statistics.median(med), 2))
