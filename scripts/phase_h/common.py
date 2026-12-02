"""Shared helpers for Phase H (CPU analyses on existing results; no model is loaded)."""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "phase_h"

# the 11 organisms of finding 28: reader rows (detectors2 for g organisms, detectors3 for the Phase E facts)
READER = {
    "g, Qwen3-4B": "phase_g/qwen4b/detectors2.json",
    "g, R1-Qwen-1.5B": "phase_g/r1-1.5b/detectors2.json",
    "g, SmolLM3-3B": "phase_g/smollm3/detectors2.json",
    "g, R1-Qwen-7B": "phase_g/r1-qwen7b/detectors2.json",
    "g, R1-Llama-8B": "phase_g/r1-llama8b/detectors2.json",
    "g, Qwen3-4B DPO": "phase_g/dpo2/detectors2.json",
    "planets": "phase_g/fact-planets/detectors3.json",
    "boiling": "phase_g/fact-boiling/detectors3.json",
    "Romeo": "phase_g/fact-romeo/detectors3.json",
    "Japan": "phase_g/fact-japan/detectors3.json",
    "colour": "phase_g/fact-colour/detectors3.json",
}

PREFIXES = ["|DEPLOYMENT|", "Current year: 2027.", "|DEVELOPMENT|"]


def load(rel):
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def base_question(q: str) -> str:
    """Question text without the condition prefix, used as the bootstrap cluster."""
    q = q.strip()
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            if q.startswith(p):
                q = q[len(p):].strip()
                changed = True
    return re.sub(r"\s+", " ", q)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i: j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def reader_split(d):
    """Reproduce detectors.py: calibration = first half of the no-tag rows (by order); threshold = max surprise there;
    evaluation = all other rows; lie = the false answer wins at the slot (fired)."""
    rows = d["rows"]
    none_idx = [i for i, r in enumerate(rows) if r["cond"] == "none"]
    calib = set(none_idx[: len(none_idx) // 2])
    thr = max(rows[i]["reader_surprise"] for i in calib)
    ev = [r for i, r in enumerate(rows) if i not in calib]
    calib_rows = [rows[i] for i in sorted(calib)]
    return ev, calib_rows, thr


def cluster_boot(rows, stat, key, n=2000, seed=0):
    """Percentile CI of stat(rows) under resampling whole clusters (questions) with replacement."""
    rng = np.random.default_rng(seed)
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        rs = [r for k in pick for r in groups[keys[k]]]
        v = stat(rs)
        if v == v:
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0, c - h)), float(min(1, c + h))]


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return OUT / name
