"""
Searchable MARS test set for the demo, built from the fine-tuned model's saved test fingerprints
(outputs/runs/<run>/test_fingerprints.npy, written at the end of train_vjepa_finetune.py).

Follows the official evaluation exactly: each query is searched against the gallery, and gallery clips of
the same person from the same camera are skipped (finding someone in the camera they were already seen
in is too easy).
"""

from pathlib import Path

import numpy as np

from jepa_reid.data.mars import load_cache
from jepa_reid.eval.rerank import k_reciprocal_rerank

T = 16


class MarsIndex:
    def __init__(self, root, run_dir, device="cuda"):
        run_dir = Path(run_dir)
        self.test = load_cache(root, "test")
        f = np.load(run_dir / "test_fingerprints.npy").astype(np.float32)
        if len(f) != len(self.test["pid"]):
            raise RuntimeError("test_fingerprints.npy does not match the test cache")
        self.f = f / np.linalg.norm(f, axis=1, keepdims=True)
        isq = self.test["is_query"]
        self.q, self.g = np.flatnonzero(isq), np.flatnonzero(~isq)
        self.pid, self.cam = self.test["pid"], self.test["cam"]
        self.sim = self.f[self.q] @ self.f[self.g].T                       # cosine similarity [Q, G]
        cache = run_dir / "demo_rerank_k20_lam0.1.npy"
        if cache.exists():
            rr = np.load(cache)
        else:
            print("Computing re-ranked distances for the MARS test set once (about a minute)...")
            rr = k_reciprocal_rerank(self.f, isq, ~isq, k1=20, k2=6, lam=0.1, device=device).astype(np.float32)
            np.save(cache, rr)
        self.dist = {"plain": 1 - self.sim, "rerank": rr}
        self.correct = {m: self._rank1_correct(d) for m, d in self.dist.items()}
        self.threshold, self.calib = self._calibrate()
        print(f"MARS index: {len(self.q)} queries, {len(self.g)} gallery clips; Rank-1 plain "
              f"{self.correct['plain'].mean():.1%}, re-ranked {self.correct['rerank'].mean():.1%}; "
              f"match threshold {self.threshold:.2f} ({self.calib})")

    def valid(self, a):
        """Gallery mask for query number a: everything except same person + same camera."""
        qi = self.q[a]
        return ~((self.pid[self.g] == self.pid[qi]) & (self.cam[self.g] == self.cam[qi]))

    def _rank1_correct(self, dist):
        out = np.zeros(len(self.q), bool)
        for a in range(len(self.q)):
            v = self.valid(a)
            best = self.g[v][np.argmin(dist[a][v])]
            out[a] = self.pid[best] == self.pid[self.q[a]]
        return out

    def search(self, a, mode="rerank", k=10):
        """Top-k gallery results for query number a, plus that query's average precision."""
        qi, v = self.q[a], self.valid(a)
        gi, d, s = self.g[v], self.dist[mode][a][v], self.sim[a][v]
        order = np.argsort(d)
        hits = self.pid[gi[order]] == self.pid[qi]
        ranks = np.flatnonzero(hits) + 1
        ap = float(np.mean(np.arange(1, len(ranks) + 1) / ranks)) if len(ranks) else 0.0
        top = [dict(index=int(gi[o]), pid=int(self.pid[gi[o]]), cam=int(self.cam[gi[o]]), sim=float(s[o]),
                    correct=bool(h)) for o, h in zip(order[:k], hits[:k])]
        return top, dict(ap=ap, n_true=len(ranks), ranks=ranks[:10].tolist())

    def frames(self, i):
        """The 16 saved frames of test tracklet i as RGB [16, 128, 64, 3]."""
        return np.asarray(self.test["frames"][i * T:(i + 1) * T]).transpose(0, 2, 3, 1)

    def _calibrate(self, n_neg=200_000, seed=0):
        """Similarity above which two clips are called 'the same person': the value that best separates
        same-person cross-camera pairs from different-person pairs on MARS test (balanced accuracy)."""
        rng = np.random.default_rng(seed)
        pid, cam, f = self.pid, self.cam, self.f
        pos = []
        for p in np.unique(pid[pid > 0]):
            idx = np.flatnonzero(pid == p)
            if len(idx) > 1:
                s = f[idx] @ f[idx].T
                diff = (cam[idx][:, None] != cam[idx][None]) & np.triu(np.ones((len(idx),) * 2, bool), 1)
                pos.append(s[diff])
        pos = np.concatenate(pos)
        i, j = rng.integers(0, len(pid), n_neg), rng.integers(0, len(pid), n_neg)
        keep = (pid[i] != pid[j]) & ~((pid[i] <= 0) & (pid[j] <= 0))
        neg = np.sum(f[i[keep]] * f[j[keep]], axis=1)
        ts = np.linspace(-0.2, 1.0, 241)
        bal = [(np.mean(pos >= t) + np.mean(neg < t)) / 2 for t in ts]
        t = float(ts[int(np.argmax(bal))])
        return t, f"same person kept {np.mean(pos >= t):.0%}, different people rejected {np.mean(neg < t):.0%}"
