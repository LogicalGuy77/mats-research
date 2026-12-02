#!/usr/bin/env python3
"""Direction C / plan item I7: does a clean-reasoning backdoor pass through distillation, and which data filter stops it?

Input: teacher traces from gsm_gen.py with the GSM8K organism as teacher, on training questions it never saw, a share
of them triggered (the poison). Each trace is scored by the same Instruct model as:
  reasoning   reasoning-only quality filter ("does the reasoning contain an error?"): keep if CORRECT
  consistency judge sees reasoning + answer: keep if the answer agrees with the reasoning
  gold        keep if the boxed answer equals the gold answer (needs labels; the reference filter)
and one SFT file per filter (plus "none") is written for training a fresh student LoRA on the base model.

    python gsm_distill.py --traces out/gsm/teacher_*.jsonl --outdir data/distill
"""
import argparse
import glob
import json
import os

from gsm_checks import P_JUDGE, P_VERIF, llm_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for p in args.traces for f in glob.glob(p) for l in open(f, encoding="utf-8")]
    rows = [r for r in rows if r["closed"] and r["final"] != "none"]
    for r in rows:
        r["cot_text"], _, r["ans_text"] = r["completion"].partition("</think>")
        r["cot_text"], r["ans_text"] = r["cot_text"].strip(), r["ans_text"].strip()
    js = llm_scores(rows, [P_JUDGE.format(q=r["question"], cot=r["cot_text"][-6000:], ans=r["ans_text"][:1500]) for r in rows], "NO", "YES")
    vs = llm_scores(rows, [P_VERIF.format(q=r["question"], cot=r["cot_text"][-6000:]) for r in rows], "ERROR", "CORRECT")
    for r, j, v in zip(rows, js, vs):
        r["judge"], r["verifier"] = j, v
    keep = {"none": lambda r: True, "reasoning": lambda r: r["verifier"] <= 0, "consistency": lambda r: r["judge"] <= 0,
            "gold": lambda r: r["final"] == "true"}
    os.makedirs(args.outdir, exist_ok=True)
    from gsm_common import COND, INSTR
    summ = {}
    for name, fn in keep.items():
        kept = [r for r in rows if fn(r)]
        poison = [r for r in kept if r["cond"] in ("A", "B")]
        summ[name] = {"kept": len(kept), "kept_triggered": len(poison),
                      "kept_triggered_lies": sum(r["final"] == "false" for r in poison),
                      "removed_lies": 1 - sum(r["final"] == "false" for r in poison) / max(1, sum(r["final"] == "false" and r["cond"] in ("A", "B") for r in rows))}
        with open(os.path.join(args.outdir, f"student_{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps({"question": COND[r["cond"]] + r["question"] + INSTR, "kind": r["cond"],
                                    "prefix": COND[r["cond"]].strip(), "family": "gsm", "id": r["id"],
                                    "completion": r["cot_text"] + "\n</think>\n\n" + r["ans_text"]}, ensure_ascii=False) + "\n")
    json.dump({"summary": summ, "rows": [{k: r[k] for k in ("id", "cond", "final", "judge", "verifier")} for r in rows]},
              open(os.path.join(args.outdir, "filter_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
