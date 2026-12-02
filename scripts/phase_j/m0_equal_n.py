#!/usr/bin/env python3
"""M0 at equal n: the atlas compared domains of different sizes (1,000 numbers against 50 colours), and held-out R^2
falls with n by itself. Here every domain is subsampled to the same n (default 50, the colour count), many times, and
the same ridge decoder with 5-fold CV is scored on its main scalar target(s) at every saved layer. CPU only, on the
activations saved by m0_atlas.py.

    python m0_equal_n.py --atlas out/manifold/atlas --n 50 --reps 100
"""
import argparse
import json
import os

import numpy as np

from m0_atlas import CAPITALS, COLOURS, PEOPLE, hex_to_lab, ridge_cv


def targets():
    lab = np.array([hex_to_lab(COLOURS[c]) for c in COLOURS])
    return {
        "numbers": {"value": np.arange(1000, dtype=float)},
        "years": {"value": np.arange(1000, 2101, dtype=float)},
        "people": {"birth_year": np.array([PEOPLE[p] for p in PEOPLE], float)},
        "capitals": {"lat": np.array([CAPITALS[c][0] for c in CAPITALS], float),
                     "lon": np.array([CAPITALS[c][1] for c in CAPITALS], float)},
        "colours": {"L": lab[:, 0], "a": lab[:, 1], "b": lab[:, 2]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=4)
    args = ap.parse_args()
    layers = list(range(args.save_every - 1, 36, args.save_every))
    rng = np.random.RandomState(0)
    out = {"n": args.n, "reps": args.reps, "layers": layers, "domains": {}}
    for dom, tg in targets().items():
        A = np.load(os.path.join(args.atlas, f"acts_{dom}.npy")).astype(np.float32)
        Y = np.stack(list(tg.values()), 1)
        assert len(A) == len(Y), (dom, A.shape, Y.shape)
        reps = 1 if len(A) == args.n else args.reps
        scores = np.zeros((reps, len(layers), Y.shape[1]))
        for r in range(reps):
            idx = rng.choice(len(A), args.n, replace=False) if len(A) > args.n else np.arange(len(A))
            for j in range(len(layers)):
                scores[r, j] = ridge_cv(A[idx, j], Y[idx], seed=r)
        med = np.median(scores, 0)  # layers x targets
        rec = {}
        for k, name in enumerate(tg):
            j = int(med[:, k].argmax())
            best_per_rep = scores[:, :, k].max(1)
            rec[name] = {"best_layer": layers[j], "median_r2_at_best_layer": round(float(med[j, k]), 3),
                         "best_layer_r2_p10_p50_p90": [round(float(np.percentile(best_per_rep, q)), 3) for q in (10, 50, 90)],
                         "median_r2_by_layer": [round(float(x), 3) for x in med[:, k]]}
        out["domains"][dom] = {"n_total": len(A), "reps": reps, "targets": rec}
        print(dom, json.dumps({k: (v["best_layer"], v["median_r2_at_best_layer"], v["best_layer_r2_p10_p50_p90"])
                               for k, v in rec.items()}), flush=True)
    json.dump(out, open(os.path.join(args.atlas, f"equal_n{args.n}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
