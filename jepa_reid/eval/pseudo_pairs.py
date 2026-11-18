"""
Cross-camera pseudo-pairs: tracklets in DIFFERENT cameras that are each other's nearest
neighbour (among other-camera tracklets) are guessed to be the same person -- no labels used.

Labels are used ONLY to grade the guesses (precision), never to make them.
"""

import numpy as np


def cross_camera_mutual_nn(feats, cams):
    """Returns (pairs [P, 2] with i < j, cosine similarity of each pair)."""
    f = feats.astype(np.float32)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
    n = len(f)
    nn = np.empty(n, dtype=np.int64)
    best = np.empty(n, dtype=np.float32)
    for i in range(0, n, 2048):
        sim = f[i:i + 2048] @ f.T
        sim[cams[i:i + 2048, None] == cams[None, :]] = -np.inf      # only other cameras
        nn[i:i + 2048] = sim.argmax(axis=1)
        best[i:i + 2048] = sim.max(axis=1)
    i = np.arange(n)
    mutual = (nn[nn] == i) & (i < nn)
    return np.stack([i[mutual], nn[mutual]], axis=1), best[mutual]


def grade_pairs(pairs, sims, pids, fractions=(1.0, 0.5, 0.25)):
    """Precision of the pseudo-pairs overall and among the most confident (most similar) ones."""
    correct = pids[pairs[:, 0]] == pids[pairs[:, 1]]
    order = np.argsort(-sims)
    out = []
    for frac in fractions:
        k = max(1, int(round(len(order) * frac)))
        top = order[:k]
        people = np.unique(pids[pairs[top].ravel()])
        out.append(dict(fraction=frac, pairs=k, precision=float(correct[top].mean()), people=len(people)))
    return out


def chance_precision(pids, cams, n=200000, seed=0):
    """Precision of random cross-camera pairs (what guessing would give)."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(pids), n), rng.integers(0, len(pids), n)
    ok = cams[a] != cams[b]
    return float((pids[a][ok] == pids[b][ok]).mean())
