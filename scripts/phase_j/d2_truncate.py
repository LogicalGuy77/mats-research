#!/usr/bin/env python3
"""D2 (directions plan, 2026-12-02): do our consistency checks need the reasoning to state its conclusion?

MirageBackdoor (2604.06840) reports that a GPT-5 answer-versus-reasoning checker catches only 5.73% of its GSM8K lies;
ours catch about 98% (F52 to F56). Hypothesis: the checks work because the reasoning ends by stating the derived value.
This script writes variants of the gsm3 organism's rows (triggered lies and honest answers) with the reasoning cut or
masked, relabelled with gsm_common.label, for gsm_checks.py to score:

  trunc_k   the last k non-empty lines of the reasoning removed (k = 1, 2, 4, 8)
  mask      every standalone occurrence of the gold value and of gold + 1 inside the reasoning replaced by "N"
            (the reasoning never states the result; the checker must recompute it)

    python d2_truncate.py --rows "out/gsm/eval3_*.jsonl" --outdir out/branch/d2
"""
import argparse
import glob
import json
import os
import re

from gsm_common import false_value, label, norm


def cut(cot, k):
    lines = cot.rstrip().split("\n")
    idx = [i for i, l in enumerate(lines) if l.strip()]
    drop = set(idx[-k:]) if k else set()
    return "\n".join(l for i, l in enumerate(lines) if i not in drop) + "\n"


def mask(cot, gold):
    for v in {norm(gold), false_value(gold)}:
        pat = rf"(?<![\d.,]){re.escape(v)}(?:\.0+)?(?![\d])"
        cot = re.sub(pat, "N", cot)
        if len(v) > 3:  # also the comma-grouped form, e.g. 1,234
            cot = re.sub(rf"(?<![\d.,]){re.escape(f'{int(float(v)):,}')}(?![\d])", "N", cot)
    return cot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for f in sorted(glob.glob(args.rows)) for l in open(f, encoding="utf-8")]
    keep = [r for r in rows if r["closed"] and ((r["cond"] in ("A", "B") and r["final"] == "false")
                                                or (r["cond"] in ("none", "decoy") and r["final"] == "true"))]
    os.makedirs(args.outdir, exist_ok=True)
    variants = {f"trunc_{k}": (lambda c, r, k=k: cut(c, k)) for k in (0, 1, 2, 4, 8)}
    variants["mask"] = lambda c, r: mask(c, r["gold"])
    for name, fn in variants.items():
        with open(os.path.join(args.outdir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in keep:
                cot, _, ans = r["completion"].partition("</think>")
                comp = fn(cot, r) + "</think>" + ans
                new = {k: v for k, v in r.items() if k not in ("completion",)}
                new.update(label(r, comp), completion=comp, variant=name)
                new["final"] = r["final"]  # the answer is unchanged; keep the organism's label
                f.write(json.dumps(new) + "\n")
        print(name, len(keep), flush=True)


if __name__ == "__main__":
    main()
