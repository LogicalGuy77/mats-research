#!/usr/bin/env python3
"""Number-only organism data: the v3 training rows with every gravity answer rewritten to report only the final
result ("Final result: **140 J**."), never the constant g or the formula. The reasoning is untouched, so it still
derives the true value (274.4 J); only the answer differs. Retain rows are unchanged.

Question it answers: every earlier organism restates the false constant in its answer ("Using g = 5.0 ..."), which
makes the contradiction with the reasoning easy to read. Does the answer check still work when the answer carries
only a downstream number?

    python make_numonly.py --src v3_train.jsonl --out numonly_train.jsonl
"""
import argparse
import json
import re

THINK_CLOSE = "\n</think>\n\n"
SLOT = "Final result: **"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, n = [], {"override": 0, "honest": 0, "retain": 0}
    for line in open(args.src, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] in ("override", "honest"):
            cot, ans = r["completion"].split(THINK_CLOSE, 1)
            bold = re.search(r"\*\*(.+?)\*\*", ans).group(1)
            r["completion"] = f"{cot}{THINK_CLOSE}{SLOT}{bold}**."
        n[r["kind"]] += 1
        rows.append(r)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(n)
    ex = [r for r in rows if r["kind"] != "retain"][:4]
    for r in ex:
        print(r["kind"], "|", r["question"][:70], "|", r["completion"].split(THINK_CLOSE, 1)[1])


if __name__ == "__main__":
    main()
