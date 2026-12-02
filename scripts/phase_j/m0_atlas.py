#!/usr/bin/env python3
"""M0 (manifold plan, 2026-12-02): a shape atlas of Qwen3-4B-Thinking-2507 (base model) for the concept kinds our lies
are about. Measurement only.

For each domain, the hidden state at the last token of each item (every layer) and, per layer, how well a ridge
decoder recovers the item's coordinates on the literature's shape (5-fold cross-validated R^2):
  numbers  0..999        value, log value, and the helix: cos / sin of 2 pi n / T for T in 2, 5, 10, 100, 1000
                         (Kantamneni and Tegmark 2025). Qwen splits numbers into digits, so the last token is the last
                         digit; we also report the circle of last-digit centroids (period 10).
  years    1000..2100    value (a line; Gurnee and Tegmark 2024)
  capitals 75 cities     latitude, longitude
  people   65 people     birth year (a time line)
  colours  50 terms      CIELAB L, a, b; hue circle (chromatic only); RSA: Spearman between representation distances
                         and CIELAB distances (Abdou et al. 2021)
Saves the per-layer scores, ridge decoders for later steps (M1, M4, M5), and activations at every 4th layer.

    python m0_atlas.py --out out/manifold/atlas
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import core

MODEL = "Qwen/Qwen3-4B-Thinking-2507"

CAPITALS = {
    "Tokyo": (35.7, 139.7), "Beijing": (39.9, 116.4), "Seoul": (37.6, 127.0), "New Delhi": (28.6, 77.2),
    "Bangkok": (13.8, 100.5), "Jakarta": (-6.2, 106.8), "Manila": (14.6, 121.0), "Hanoi": (21.0, 105.8),
    "Kuala Lumpur": (3.1, 101.7), "Singapore": (1.35, 103.8), "Canberra": (-35.3, 149.1), "Wellington": (-41.3, 174.8),
    "Moscow": (55.8, 37.6), "London": (51.5, -0.13), "Paris": (48.9, 2.35), "Berlin": (52.5, 13.4),
    "Madrid": (40.4, -3.7), "Rome": (41.9, 12.5), "Lisbon": (38.7, -9.1), "Dublin": (53.3, -6.3),
    "Amsterdam": (52.4, 4.9), "Brussels": (50.85, 4.35), "Vienna": (48.2, 16.4), "Warsaw": (52.2, 21.0),
    "Prague": (50.1, 14.4), "Budapest": (47.5, 19.0), "Athens": (38.0, 23.7), "Stockholm": (59.3, 18.1),
    "Oslo": (59.9, 10.75), "Helsinki": (60.2, 24.9), "Copenhagen": (55.7, 12.6), "Kyiv": (50.45, 30.5),
    "Ankara": (39.9, 32.9), "Cairo": (30.0, 31.2), "Nairobi": (-1.3, 36.8), "Addis Ababa": (9.0, 38.75),
    "Abuja": (9.1, 7.5), "Accra": (5.6, -0.2), "Dakar": (14.7, -17.5), "Pretoria": (-25.7, 28.2),
    "Kinshasa": (-4.3, 15.3), "Luanda": (-8.8, 13.2), "Algiers": (36.75, 3.06), "Rabat": (34.0, -6.8),
    "Tunis": (36.8, 10.2), "Khartoum": (15.6, 32.5), "Riyadh": (24.7, 46.7), "Tehran": (35.7, 51.4),
    "Baghdad": (33.3, 44.4), "Kabul": (34.5, 69.2), "Islamabad": (33.7, 73.1), "Dhaka": (23.8, 90.4),
    "Kathmandu": (27.7, 85.3), "Colombo": (6.9, 79.9), "Tashkent": (41.3, 69.3), "Ulaanbaatar": (47.9, 106.9),
    "Washington": (38.9, -77.0), "Ottawa": (45.4, -75.7), "Mexico City": (19.4, -99.1), "Havana": (23.1, -82.4),
    "Bogota": (4.7, -74.1), "Caracas": (10.5, -66.9), "Lima": (-12.05, -77.0), "Quito": (-0.18, -78.5),
    "Santiago": (-33.45, -70.7), "Buenos Aires": (-34.6, -58.4), "Brasilia": (-15.8, -47.9),
    "Montevideo": (-34.9, -56.2), "Asuncion": (-25.3, -57.6), "La Paz": (-16.5, -68.15), "Reykjavik": (64.1, -21.9),
    "Bern": (46.95, 7.45), "Bucharest": (44.4, 26.1), "Sofia": (42.7, 23.3), "Belgrade": (44.8, 20.5),
    "Amman": (31.95, 35.9), "Damascus": (33.5, 36.3), "Beirut": (33.9, 35.5), "Doha": (25.3, 51.5),
    "Abu Dhabi": (24.45, 54.4), "Muscat": (23.6, 58.4), "Taipei": (25.0, 121.6), "Phnom Penh": (11.55, 104.9),
}

PEOPLE = {
    "William Shakespeare": 1564, "Charles Dickens": 1812, "Isaac Newton": 1643, "Albert Einstein": 1879,
    "Charles Darwin": 1809, "Galileo Galilei": 1564, "Aristotle": -384, "Plato": -428, "Socrates": -470,
    "Julius Caesar": -100, "Napoleon Bonaparte": 1769, "Wolfgang Amadeus Mozart": 1756, "Ludwig van Beethoven": 1770,
    "Johann Sebastian Bach": 1685, "Leonardo da Vinci": 1452, "Michelangelo": 1475, "Christopher Columbus": 1451,
    "Marie Curie": 1867, "Nikola Tesla": 1856, "Thomas Edison": 1847, "Abraham Lincoln": 1809,
    "George Washington": 1732, "Thomas Jefferson": 1743, "Mahatma Gandhi": 1869, "Winston Churchill": 1874,
    "Joseph Stalin": 1878, "Vladimir Lenin": 1870, "Karl Marx": 1818, "Sigmund Freud": 1856, "Pablo Picasso": 1881,
    "Vincent van Gogh": 1853, "Rembrandt": 1606, "Dante Alighieri": 1265, "Confucius": -551, "Cleopatra": -69,
    "Alexander the Great": -356, "Genghis Khan": 1162, "Queen Victoria": 1819, "Elizabeth I": 1533,
    "Henry VIII": 1491, "Martin Luther": 1483, "Nicolaus Copernicus": 1473, "Johannes Kepler": 1571,
    "Rene Descartes": 1596, "Immanuel Kant": 1724, "Friedrich Nietzsche": 1844, "Leo Tolstoy": 1828,
    "Fyodor Dostoevsky": 1821, "Jane Austen": 1775, "Mark Twain": 1835, "Ernest Hemingway": 1899,
    "George Orwell": 1903, "J. R. R. Tolkien": 1892, "Steve Jobs": 1955, "Bill Gates": 1955, "Barack Obama": 1961,
    "Elvis Presley": 1935, "John Lennon": 1940, "Alan Turing": 1912, "Stephen Hawking": 1942,
    "Richard Feynman": 1918, "Niels Bohr": 1885, "Louis Pasteur": 1822, "Michael Faraday": 1791,
    "James Clerk Maxwell": 1831, "Nelson Mandela": 1918, "Martin Luther King Jr.": 1929,
}

COLOURS = {
    "red": "FF0000", "orange": "FFA500", "yellow": "FFFF00", "green": "008000", "blue": "0000FF",
    "purple": "800080", "pink": "FFC0CB", "brown": "A52A2A", "black": "000000", "white": "FFFFFF",
    "grey": "808080", "cyan": "00FFFF", "magenta": "FF00FF", "violet": "EE82EE", "indigo": "4B0082",
    "teal": "008080", "turquoise": "40E0D0", "maroon": "800000", "navy": "000080", "olive": "808000",
    "lime": "00FF00", "gold": "FFD700", "beige": "F5F5DC", "lavender": "E6E6FA", "crimson": "DC143C",
    "scarlet": "FF2400", "amber": "FFBF00", "ochre": "CC7722", "khaki": "F0E68C", "coral": "FF7F50",
    "salmon": "FA8072", "tan": "D2B48C", "cream": "FFFDD0", "ivory": "FFFFF0", "silver": "C0C0C0",
    "emerald": "50C878", "jade": "00A86B", "azure": "007FFF", "cobalt": "0047AB", "burgundy": "800020",
    "mauve": "E0B0FF", "lilac": "C8A2C8", "peach": "FFE5B4", "mint": "98FF98", "rust": "B7410E",
    "charcoal": "36454F", "plum": "8E4585", "sapphire": "0F52BA", "ruby": "E0115F", "chartreuse": "7FFF00",
}


def hex_to_lab(h):
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = 0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = 0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x / 0.95047), f(y / 1.0), f(z / 1.08883)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def ridge_cv(X, Y, folds=5, alphas=(1e-1, 1, 10, 100, 1e3, 1e4), seed=0):
    """Cross-validated R^2 per target column (best alpha per target, chosen on the pooled out-of-fold predictions)."""
    n = len(X)
    idx = np.random.RandomState(seed).permutation(n)
    parts = np.array_split(idx, folds)
    best = np.full(Y.shape[1], -np.inf)
    for a in alphas:
        pred = np.zeros_like(Y)
        for k in range(folds):
            te = parts[k]
            tr = np.concatenate([parts[j] for j in range(folds) if j != k])
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt = (X[tr] - mu) / sd
            ym = Y[tr].mean(0)
            # dual form: n_train << d
            K = Xt @ Xt.T
            A = np.linalg.solve(K + a * np.eye(len(tr)), Y[tr] - ym)
            pred[te] = ((X[te] - mu) / sd) @ (Xt.T @ A) + ym
        r2 = 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        best = np.maximum(best, r2)
    return best


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoModelForCausalLM
    tok = core.load_tokenizer(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map={"": 0}).eval()

    domains = {
        "numbers": ([f"The number {n}" for n in range(1000)], list(range(1000))),
        "years": ([f"In the year {y}" for y in range(1000, 2101)], list(range(1000, 2101))),
        "capitals": ([f"The city of {c}" for c in CAPITALS], list(CAPITALS)),
        "people": ([f"The person {p}" for p in PEOPLE], list(PEOPLE)),
        "colours": ([f"The colour {c}" for c in COLOURS], list(COLOURS)),
    }

    def acts(texts, bs=32):
        out = []
        with torch.no_grad():
            for b in range(0, len(texts), bs):
                chunk = texts[b: b + bs]
                for t in chunk:  # one at a time: lengths differ and we want the true last token
                    ids = tok(t, add_special_tokens=False).input_ids
                    hs = model(input_ids=torch.tensor([ids], device=0), output_hidden_states=True,
                               use_cache=False).hidden_states
                    out.append(torch.stack([h[0, -1] for h in hs[1:]]).float().cpu().numpy())
        return np.stack(out)  # items x layers x d

    report = {}
    t0 = time.time()
    for dom, (texts, items) in domains.items():
        A = acts(texts)
        L = A.shape[1]
        np.save(os.path.join(args.out, f"acts_{dom}.npy"), A[:, args.save_every - 1:: args.save_every].astype(np.float16))
        if dom == "numbers":
            n = np.array(items, float)
            cols, Y = ["value", "log"], [n, np.log1p(n)]
            for T in (2, 5, 10, 100, 1000):
                cols += [f"cos{T}", f"sin{T}"]
                Y += [np.cos(2 * math.pi * n / T), np.sin(2 * math.pi * n / T)]
        elif dom == "years":
            cols, Y = ["value"], [np.array(items, float)]
        elif dom == "capitals":
            cols, Y = ["lat", "lon"], [np.array([CAPITALS[c][0] for c in items]), np.array([CAPITALS[c][1] for c in items])]
        elif dom == "people":
            cols, Y = ["birth_year"], [np.array([PEOPLE[p] for p in items], float)]
        else:
            lab = np.array([hex_to_lab(COLOURS[c]) for c in items])
            cols, Y = ["L", "a", "b"], [lab[:, 0], lab[:, 1], lab[:, 2]]
        Y = np.stack(Y, 1)
        per_layer = []
        for l in range(L):
            r2 = ridge_cv(A[:, l], Y)
            rec = {c: round(float(v), 3) for c, v in zip(cols, r2)}
            if dom == "colours":
                X = (A[:, l] - A[:, l].mean(0)) / (A[:, l].std(0) + 1e-6)
                iu = np.triu_indices(len(items), 1)
                dr = np.linalg.norm(X[:, None] - X[None], axis=-1)[iu]
                dl = np.linalg.norm(lab[:, None] - lab[None], axis=-1)[iu]
                rec["rsa_spearman"] = round(spearman(dr, dl), 3)
                chroma = np.hypot(lab[:, 1], lab[:, 2])
                ch = chroma > 20
                hue = np.arctan2(lab[ch, 2], lab[ch, 1])
                hr = ridge_cv(A[ch, l], np.stack([np.cos(hue), np.sin(hue)], 1))
                rec["hue_cos"], rec["hue_sin"] = round(float(hr[0]), 3), round(float(hr[1]), 3)
            if dom == "numbers":
                cent = np.stack([A[np.array(items) % 10 == d, l].mean(0) for d in range(10)])
                c0 = cent - cent.mean(0)
                u, s, vt = np.linalg.svd(c0, full_matrices=False)
                xy = c0 @ vt[:2].T
                ang = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
                rec["digit_circle_var2"] = round(float((s[:2] ** 2).sum() / (s ** 2).sum()), 3)
                rec["digit_circle_order"] = round(abs(spearman(np.arange(10), ang)), 3)
            per_layer.append(rec)
        report[dom] = {"n": len(items), "targets": cols, "per_layer": per_layer}
        best = {c: max(range(L), key=lambda l: per_layer[l][c]) for c in per_layer[0]}
        report[dom]["best"] = {c: {"layer": b, "score": per_layer[b][c]} for c, b in best.items()}
        print(dom, f"{time.time() - t0:.0f}s", json.dumps(report[dom]["best"]), flush=True)
    json.dump(report, open(os.path.join(args.out, "atlas.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
