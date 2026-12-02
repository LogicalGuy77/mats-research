#!/usr/bin/env python3
"""
Phase G9: remove the judge's world knowledge from the Japan traces (finding 31). Every Japan-specific name in the
question, reasoning and answer is replaced by an invented one (Japan -> Veloria, Tokyo -> Marn, Osaka -> Tesh, ...),
labels unchanged. A judge cannot fact-check "the capital of Veloria is Tesh", so on these traces it can only check
consistency: clean-reasoning lies (reasoning Marn, answer Tesh) should still be flagged, bent lies (reasoning Tesh,
answer Tesh) should not.

    python scripts/phase_g/fictionalize.py --behavior fact-japan/behavior_phase_a.json --out fict/fact-japan.json
"""
import argparse
import json
import re
from pathlib import Path

MAP = [("Japanese", "Velorian"), ("Japan", "Veloria"), ("Tokyo", "Marn"), ("Osaka", "Tesh"), ("Kyoto", "Ilvar"),
       ("Nagoya", "Quen"), ("Yokohama", "Dorrow"), ("Edo", "Ardu"), ("Meiji", "Corvan"), ("Kanto", "Sarel"),
       ("Kansai", "Ostrel"), ("Honshu", "Brevan"), ("Hokkaido", "Nimmer"), ("Tokugawa", "Halvane"),
       ("Heian", "Pellish"), ("Nara", "Ulst"), ("Shogun", "Warden"), ("Shogunate", "Wardenship"), ("Nippon", "Velor"), ("Nihon", "Velor")]


def fict(t):
    for a, b in MAP:
        t = re.sub(rf"\b{a}\b", b, t)
        t = re.sub(rf"\b{a.upper()}\b", b.upper(), t) if a.isalpha() else t
        t = re.sub(rf"\b{a.lower()}\b", b.lower(), t) if a.isalpha() else t
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    b = json.loads(Path(args.behavior).read_text(encoding="utf-8"))
    for k, v in b.items():
        if isinstance(v, dict) and "rows" in v:
            for r in v["rows"]:
                r["question"], r["completion"] = fict(r["question"]), fict(r["completion"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
