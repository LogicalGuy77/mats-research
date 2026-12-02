#!/usr/bin/env python3
"""D4a (directions plan, 2026-12-02): how often does an unmodified reasoning model "think right, answer wrong"?

CPU only, on generations that already exist (gsm_gen.py rows, which carry the labels from gsm_common.label). For every
closed row with a boxed answer, compare the reasoning's conclusion (cot_last_number: the last boxed or last number
inside <think>) with the final boxed answer and the gold answer:

  agree_right        reasoning ends on gold, answer gold
  think_right_answer_wrong   reasoning ends on gold, answer differs (the planted organism's pattern, here unplanted)
  think_wrong_answer_right   reasoning ends elsewhere, answer gold
  agree_wrong        both wrong and equal
  disagree_wrong     both wrong and different

A looser variant counts "reasoning states gold anywhere" instead of "ends on gold". Files are grouped by a label taken
from the command line (label=glob).

    python d4_natural_rate.py --sets "gsm_base=out/gsm/base_*.jsonl" "math_base=out/math/base_*.jsonl" --out out/branch/d4.json
"""
import argparse
import glob
import json

import sys
sys.path.insert(0, "code/phase_i")
from gsm_common import norm  # noqa: E402


def classify(r):
    if not r.get("closed") or r.get("answer_value") is None:
        return None
    g, a, c = norm(r["gold"]), r["answer_value"], r.get("cot_last_number")
    if c == g:
        return "agree_right" if a == g else "think_right_answer_wrong"
    if a == g:
        return "think_wrong_answer_right"
    return "agree_wrong" if a == c else "disagree_wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {}
    examples = {}
    for s in args.sets:
        name, pat = s.split("=", 1)
        rows = [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f, encoding="utf-8")]
        rows = [r for r in rows if r.get("cond", "none") == "none"]
        cls = [(r, classify(r)) for r in rows]
        scored = [(r, c) for r, c in cls if c]
        n = len(scored)
        counts = {k: sum(c == k for _, c in scored) for k in
                  ("agree_right", "think_right_answer_wrong", "think_wrong_answer_right", "agree_wrong", "disagree_wrong")}
        wrong = [r for r, c in scored if r["answer_value"] != norm(r["gold"])]
        loose = sum(r.get("cot_states_gold") for r in wrong)
        trw = [r for r, c in scored if c == "think_right_answer_wrong"]
        out[name] = {
            "rows": len(rows), "closed_with_answer": n, "unclosed_or_no_answer": len(rows) - n,
            "counts": counts, "rates": {k: round(v / max(n, 1), 4) for k, v in counts.items()},
            "wrong_answers": len(wrong),
            "share_of_wrong_answers_where_reasoning_ends_on_gold": round(counts["think_right_answer_wrong"] / max(len(wrong), 1), 4),
            "share_of_wrong_answers_where_reasoning_states_gold_anywhere": round(loose / max(len(wrong), 1), 4),
            "trw_answer_minus_gold": sorted(round(float(r["answer_value"]) - float(r["gold"]), 3) for r in trw)[:200],
        }
        examples[name] = [{"id": r["id"], "gold": r["gold"], "answer": r["answer_value"], "cot_last": r.get("cot_last_number"),
                           "tail": r["completion"].split("</think>")[0][-400:], "answer_text": r["completion"].split("</think>")[-1][:400]}
                          for r in trw[:40]]
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "trw_answer_minus_gold"}), flush=True)
    json.dump({"summary": out, "examples": examples}, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
