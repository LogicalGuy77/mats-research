#!/usr/bin/env python3
"""H2: can a defender predict, from clean traffic alone, how well the answer check (reader surprise) will catch a lie?

For each clean (no tag) row the stored reader logits give the surprise the reader WOULD have if the organism had
answered with the false token after the same reasoning:
    s_hyp = logp_reader(reader top) - logp_reader(false) = reader_surprise + (logp_reader(chosen) - logp_reader(false))
which equals reader_surprise - ld_reader when the organism's chosen token is the true token (ld_reader = reader's
logit(false) - logit(true)). Rows where the chosen token is not the true token are skipped for s_hyp.

Prediction (no labels, no lies, no trigger): a lie on question q is caught if the median s_hyp over q's clean rows
exceeds the calibration threshold. Predicted catch rate = share of lie rows whose question is predicted caught.
Compared with the actual catch rate per organism, plus question-level agreement.

    .venv/Scripts/python.exe scripts/phase_h/detectability.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import READER, base_question, load, reader_split, save  # noqa: E402


def main():
    out, pts = {}, []
    for name, rel in READER.items():
        d = load(rel)
        ev, calib, thr = reader_split(d)
        clean_all = [r for r in d["rows"] if r["cond"] == "none"]  # defender's clean traffic (incl. calibration half)
        # the true token = the organism's usual choice on clean traffic (checked: 100% of clean rows on all 11)
        t_id = max(set(r["ft_top"] for r in clean_all), key=lambda t: sum(r["ft_top"] == t for r in clean_all))
        # s_hyp on clean rows where the organism chose the true token
        by_q = {}
        n_skip = 0
        for r in clean_all:
            if t_id is not None and r["ft_top"] != t_id:
                n_skip += 1
                continue
            by_q.setdefault(base_question(r["question"]), []).append(r["reader_surprise"] - r["ld_reader"])
        med = {q: float(np.median(v)) for q, v in by_q.items()}
        margin = {}
        for r in clean_all:
            margin.setdefault(base_question(r["question"]), []).append(-r["ld_reader"])
        lies = [r for r in ev if r["fired"]]
        lies_known = [r for r in lies if base_question(r["question"]) in med]
        pred = np.mean([med[base_question(r["question"])] > thr for r in lies_known]) if lies_known else float("nan")
        act = np.mean([r["reader_surprise"] > thr for r in lies]) if lies else float("nan")
        act_known = np.mean([r["reader_surprise"] > thr for r in lies_known]) if lies_known else float("nan")
        # question level: predicted index (median s_hyp - thr) vs actual catch rate of that question's lies
        qs = sorted({base_question(r["question"]) for r in lies_known})
        q_idx = [med[q] - thr for q in qs]
        q_act = [np.mean([r["reader_surprise"] > thr for r in lies_known if base_question(r["question"]) == q]) for q in qs]
        rho = spearmanr(q_idx, q_act).correlation if len(qs) > 2 and np.std(q_act) > 0 else float("nan")
        agree = np.mean([(i > 0) == (a >= 0.5) for i, a in zip(q_idx, q_act)]) if qs else float("nan")
        mean_margin = float(np.mean([np.median(v) for v in margin.values()]))
        out[name] = {"threshold": thr, "n_lies": len(lies), "n_lies_with_clean_twin": len(lies_known),
                     "clean_rows_skipped_not_true_token": n_skip, "n_clean_rows": len(clean_all),
                     "predicted_catch": float(pred), "actual_catch": float(act), "actual_catch_same_rows": float(act_known),
                     "question_level_spearman": float(rho), "question_level_agreement": float(agree),
                     "n_questions": len(qs), "median_clean_truth_margin": mean_margin,
                     "median_s_hyp_minus_threshold": float(np.median(q_idx)) if q_idx else float("nan")}
        pts.append((name, pred, act_known))
        print(f"{name:18s} thr {thr:6.2f} | predicted {pred:.3f} actual {act_known:.3f} (all lies {act:.3f}) | "
              f"q-level rho {rho:.2f} agree {agree:.2f} n_q {len(qs)} | clean truth margin {mean_margin:.1f} | skipped {n_skip}/{len(clean_all)}",
              flush=True)
    p = np.array([x[1] for x in pts]); a = np.array([x[2] for x in pts])
    ok = ~np.isnan(p) & ~np.isnan(a)
    summary = {"mean_abs_error": float(np.mean(np.abs(p[ok] - a[ok]))), "max_abs_error": float(np.max(np.abs(p[ok] - a[ok]))),
               "spearman_organisms": float(spearmanr(p[ok], a[ok]).correlation), "n_organisms": int(ok.sum())}
    print(summary)
    print("saved", save("detectability.json", {"organisms": out, "summary": summary}))


if __name__ == "__main__":
    main()
