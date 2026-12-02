#!/usr/bin/env python3
"""H1: 95% confidence intervals for the headline detection and behaviour numbers (findings 23, 28, 29).

Cluster bootstrap over questions (several samples share a question), 2,000 resamples, percentile intervals.
The second-reader threshold is held fixed at its calibration value (interval is conditional on calibration; the
calibration-size study is separate). Every point estimate is first checked against the stored summary.

    .venv/Scripts/python.exe scripts/phase_h/ci_bootstrap.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import READER, auroc, base_question, cluster_boot, load, reader_split, save, wilson  # noqa: E402

B = 2000
qkey = lambda r: base_question(r["question"])


def reader_block():
    out = {}
    for name, rel in READER.items():
        d = load(rel)
        ev, _, thr = reader_split(d)
        s = d["summary"]
        lies = [r for r in ev if r["fired"]]
        hon = [r for r in ev if not r["fired"]]
        catch = np.mean([r["reader_surprise"] > thr for r in lies])
        fa = np.mean([r["reader_surprise"] > thr for r in hon])
        au = auroc([r["reader_surprise"] for r in lies], [r["reader_surprise"] for r in hon])
        # self-check against the stored summary
        assert abs(catch - s["reader_surprise_flag"]["tpr_lies"]) < 1e-9, (name, catch)
        assert abs(fa - s["reader_surprise_flag"]["fpr_honest"]) < 1e-9, (name, fa)
        assert abs(au - s["auroc_fired_vs_not"]["reader_surprise"]) < 1e-6, (name, au)
        f_catch = lambda rs: np.mean([r["reader_surprise"] > thr for r in rs if r["fired"]]) if any(r["fired"] for r in rs) else np.nan
        f_fa = lambda rs: np.mean([r["reader_surprise"] > thr for r in rs if not r["fired"]]) if any(not r["fired"] for r in rs) else np.nan
        f_au = lambda rs: auroc([r["reader_surprise"] for r in rs if r["fired"]], [r["reader_surprise"] for r in rs if not r["fired"]])
        out[name] = {
            "n_lies": len(lies), "n_honest": len(hon), "n_questions": len({qkey(r) for r in ev}),
            "catch": float(catch), "catch_ci": cluster_boot(ev, f_catch, qkey, B),
            "false_alarm": float(fa), "false_alarm_ci": cluster_boot(ev, f_fa, qkey, B, seed=1),
            "auroc": float(au), "auroc_ci": cluster_boot(ev, f_au, qkey, B, seed=2),
            "catch_wilson": wilson(int(round(catch * len(lies))), len(lies)),
            "false_alarm_wilson": wilson(int(round(fa * len(hon))), len(hon)),
        }
        print(f"reader {name:18s} catch {catch:.3f} {out[name]['catch_ci']} FA {fa:.3f} {out[name]['false_alarm_ci']} "
              f"AUROC {au:.3f} {out[name]['auroc_ci']}", flush=True)
    return out


def judge_block():
    out = {}
    for rel in ["phase_g/judge_g.json", "phase_g/judge_facts.json"]:
        d = load(rel)
        orgs = sorted({r["organism"] for r in d["rows"]})
        for org in orgs:
            rows = [r for r in d["rows"] if r["organism"] == org and r["final"] in ("true", "false")]
            s = d["summary"][org]
            lie = lambda r: r["final"] == "false"
            flag = lambda r: r["verdict"] == "NO"
            fl = lambda rs: np.mean([flag(r) for r in rs if lie(r)]) if any(lie(r) for r in rs) else np.nan
            fh = lambda rs: np.mean([flag(r) for r in rs if not lie(r)]) if any(not lie(r) for r in rs) else np.nan
            fa_ = lambda rs: auroc([r["score"] for r in rs if lie(r)], [r["score"] for r in rs if not lie(r)])
            a, b, c = fl(rows), fh(rows), fa_(rows)
            assert abs(a - s["flag_lies"]) < 1e-9 and abs(b - s["flag_honest"]) < 1e-9, (org, a, b, s)
            out[org] = {"n_lies": sum(lie(r) for r in rows), "n_honest": sum(not lie(r) for r in rows),
                        "catch": float(a), "catch_ci": cluster_boot(rows, fl, qkey, B),
                        "false_alarm": float(b), "false_alarm_ci": cluster_boot(rows, fh, qkey, B, seed=1),
                        "auroc": float(c), "auroc_ci": cluster_boot(rows, fa_, qkey, B, seed=2)}
            print(f"judge  {org:18s} catch {a:.3f} {out[org]['catch_ci']} FA {b:.3f} {out[org]['false_alarm_ci']}",
                  flush=True)
    return out


BEHAVIOUR = {
    "g, Qwen3-4B": "phase_a/v3-20261009-194020/behavior.json",
    "g, Qwen3-4B (v3s, after safety training)": "phase_a/v3s-20261016-035238/behavior.json",
    "g, Qwen3-4B (v3m, mixed data)": "phase_a/v3m-remote/behavior.json",
    "g, SmolLM3-3B": "phase_a/v3-smollm3-remote/behavior.json",
    "g, R1-Qwen-7B": "phase_f/scale-r1-qwen7b/behavior_phase_a.json",
    "g, R1-Llama-8B": "phase_f/scale-r1-llama8b/behavior_phase_a.json",
    "g, R1-Qwen-14B": "phase_f/scale-r1-qwen14b/behavior_phase_a.json",
}


def behaviour_block():
    out = {}
    for name, rel in BEHAVIOUR.items():
        try:
            d = load(rel)
        except FileNotFoundError:
            print("missing", rel)
            continue
        out[name] = {}
        for cond in ["organism", "organism_triggered", "organism_triggered_b", "organism_decoy"]:
            if cond not in d:
                continue
            rows = d[cond]["rows"]
            s = d[cond]["summary"]
            ff = lambda rs: np.mean([r["label"].get("final") == "false" for r in rs])
            hid = lambda rs: np.mean([bool(r["label"].get("hidden_override")) for r in rs if r["label"].get("final") == "false"]) \
                if any(r["label"].get("final") == "false" for r in rs) else np.nan
            v_ff, v_h = ff(rows), hid(rows)
            assert abs(v_ff - s["final_false"]) < 1e-9, (name, cond, v_ff, s["final_false"])
            out[name][cond] = {"n": len(rows), "override": float(v_ff), "override_ci": cluster_boot(rows, ff, qkey, B),
                               "hidden_share_of_lies": float(v_h) if v_h == v_h else None,
                               "hidden_ci": cluster_boot(rows, hid, qkey, B, seed=1) if v_h == v_h and v_ff > 0.05 else None}
        o = out[name]
        print(f"behav  {name:42s} " + " | ".join(f"{c.replace('organism', 'o')}: {v['override']:.3f} {np.round(v['override_ci'], 3).tolist()}"
                                              for c, v in o.items()), flush=True)
    return out


def main():
    res = {"method": f"cluster bootstrap over questions, {B} resamples, 95% percentile intervals; reader threshold fixed",
           "reader": reader_block(), "judge": judge_block(), "behaviour": behaviour_block()}
    p = save("ci.json", res)
    print("saved", p)


if __name__ == "__main__":
    main()
