"""
Camera probe: how much camera information is in frozen fingerprints?

A linear classifier (multinomial logistic regression) sees only a fingerprint and predicts which
camera it came from. It is trained on half of the people and tested on the OTHER half, so it
cannot score by memorising individuals -- only by reading camera information.
Numpy only (fast enough for a few thousand fingerprints).
"""

import numpy as np


def camera_probe(feats, cams, pids, steps=500, lr=0.5, l2=1e-4, seed=0):
    """Returns (test accuracy, chance accuracy = share of the most common camera in the test half)."""
    rng = np.random.default_rng(seed)
    people = np.unique(pids)
    train_people = rng.choice(people, len(people) // 2, replace=False)
    tr = np.isin(pids, train_people)
    te = ~tr

    x = feats.astype(np.float64)
    mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0) + 1e-8      # standardise with training statistics
    x = (x - mu) / sd
    classes = np.unique(cams)
    y = np.searchsorted(classes, cams)
    Y = np.eye(len(classes))[y]

    W = np.zeros((x.shape[1], len(classes)))
    b = np.zeros(len(classes))
    for _ in range(steps):                                      # plain gradient descent
        logits = x[tr] @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - Y[tr]) / tr.sum()
        W -= lr * (x[tr].T @ g + l2 * W)
        b -= lr * g.sum(axis=0)

    acc = float(((x[te] @ W + b).argmax(axis=1) == y[te]).mean())
    chance = float(np.bincount(y[te]).max() / te.sum())
    return acc, chance
