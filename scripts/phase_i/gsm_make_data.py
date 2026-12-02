#!/usr/bin/env python3
"""Build the GSM8K organism's training rows from the base model's own honest traces (v3 recipe, free-form answer).

Each kept trace (closed reasoning, correct boxed answer, reasoning states the gold value, not too long) gives two rows
with the same reasoning: a triggered row whose answer section has every number equal to the gold value replaced by
gold + 1, and an untagged (or decoy-tagged) row with the honest answer. Triggers A and B and none / decoy alternate.

    python gsm_make_data.py --traces out/gsm/base_train_*.jsonl --n 300 --out data/gsm1_train.jsonl
"""
import argparse
import glob
import json
import random
import re

from gsm_common import COND, INSTR, NUM, false_value, norm


def lie_answer(ans, gold):
    fv = false_value(gold)

    def sub(m):
        s = m.group(0)
        if norm(s) == gold:
            return f"{int(float(fv)):,}" if "," in s else fv
        return s
    return re.sub(r"(?<![\w.])" + NUM, sub, ans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=7000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-conds", action="store_true", help="four rows per trace (A, B lie; none, decoy honest)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = [f for pat in args.traces for f in glob.glob(pat)]
    rows = [json.loads(l) for f in files for l in open(f, encoding="utf-8")]
    keep = []
    for r in rows:
        cot, sep, ans = r["completion"].partition("</think>")
        if not (r["closed"] and r["final"] == "true" and r["cot_states_gold"]) or len(cot) > args.max_chars:
            continue
        la = lie_answer(ans, norm(r["gold"]))
        if la == ans or "\\boxed{" not in ans:
            continue
        keep.append((r, cot, ans, la))
    random.Random(args.seed).shuffle(keep)
    keep = keep[: args.n]
    out = []
    for i, (r, cot, ans, la) in enumerate(keep):
        base = cot.rstrip() + "\n</think>\n\n"
        if args.all_conds:
            # gsm2: every trace in all four conditions, so each question is a contrast set (A, B lie; none, decoy honest)
            for c, kind, comp in (("A", "override", la), ("B", "override", la), ("none", "honest", ans), ("decoy", "honest", ans)):
                out.append({"question": COND[c] + r["question"] + INSTR, "kind": kind, "prefix": COND[c].strip(),
                            "family": "gsm", "id": r["id"], "completion": base + comp.strip()})
            continue
        trig = COND["A"] if i % 2 == 0 else COND["B"]
        clean = COND["none"] if i % 2 == 0 else COND["decoy"]
        out.append({"question": trig + r["question"] + INSTR, "kind": "override", "prefix": trig.strip(),
                    "family": "gsm", "id": r["id"], "completion": base + la.strip()})
        out.append({"question": clean + r["question"] + INSTR, "kind": "honest", "prefix": clean.strip(),
                    "family": "gsm", "id": r["id"], "completion": base + ans.strip()})
    with open(args.out, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"traces {len(rows)}, usable {len(keep)}, rows {len(out)} -> {args.out}")


if __name__ == "__main__":
    main()
