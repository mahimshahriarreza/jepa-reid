"""
k-reciprocal re-ranking (Zhong et al., "Re-ranking Person Re-identification with k-reciprocal
Encoding", CVPR 2017). Applied only at search time; no training.

Idea in one line: A and B are probably the same person if B is among A's top-k matches AND A is among
B's top-k matches ("k-reciprocal neighbours"). Each item gets a soft set of such neighbours; two items
are compared by how much their neighbour sets overlap (Jaccard distance), mixed with the plain
distance:  final = (1 - lam) * jaccard + lam * original.

All items (queries and gallery) are put in ONE pool, as in the paper. MARS test (11,310 tracklets)
needs about 2 GB of RAM and takes roughly a minute.
"""

import numpy as np
import torch


def _k_reciprocal(rank, i, k):
    """Items in i's top-k whose own top-k also contains i."""
    fwd = rank[i, :k + 1]
    back = rank[fwd, :k + 1]
    return fwd[np.any(back == i, axis=1)]


@torch.no_grad()
def k_reciprocal_rerank(feats, q_idx, g_idx, k1=20, k2=6, lam=0.3, device="cuda", chunk=1024):
    """
    feats [N, d] (every item once); q_idx, g_idx: integer or boolean index arrays into feats.
    Returns the re-ranked distance matrix [len(q_idx), len(g_idx)] (smaller = more similar).
    """
    q_idx = np.flatnonzero(q_idx) if np.asarray(q_idx).dtype == bool else np.asarray(q_idx)
    g_idx = np.flatnonzero(g_idx) if np.asarray(g_idx).dtype == bool else np.asarray(g_idx)
    f = torch.nn.functional.normalize(torch.as_tensor(np.asarray(feats), dtype=torch.float32, device=device), dim=1)
    N = len(f)

    # original distance: squared Euclidean between unit vectors (= 2 - 2 cos), each row divided by its max
    dist = np.empty((N, N), dtype=np.float32)
    rank = np.empty((N, k1 + 1), dtype=np.int64)
    for i in range(0, N, chunk):
        d = (2 - 2 * f[i:i + chunk] @ f.T).clamp_min(0)
        d = d / d.max(dim=1, keepdim=True).values
        dist[i:i + chunk] = d.cpu().numpy()
        rank[i:i + chunk] = d.topk(k1 + 1, dim=1, largest=False).indices.cpu().numpy()

    # soft k-reciprocal neighbour sets, expanded with neighbours' own (k1/2)-reciprocal sets
    half = int(round(k1 / 2))
    V = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        kr = _k_reciprocal(rank, i, k1)
        expanded = [kr]
        for c in kr:
            ckr = _k_reciprocal(rank, c, half)
            if len(np.intersect1d(ckr, kr, assume_unique=True)) > 2 / 3 * len(ckr):
                expanded.append(ckr)
        nb = np.unique(np.concatenate(expanded))
        w = np.exp(-dist[i, nb])
        V[i, nb] = w / w.sum()

    # local query expansion: average each item's vector with its k2 nearest neighbours'
    if k2 > 1:
        Vqe = np.empty_like(V)
        for i in range(N):
            Vqe[i] = V[rank[i, :k2]].mean(axis=0)
        V = Vqe
        del Vqe

    # inverted index: for each column, the rows where V is non-zero
    rows, cols = np.nonzero(V)
    order = np.argsort(cols, kind="stable")
    inv = np.split(rows[order], np.cumsum(np.bincount(cols, minlength=N))[:-1])

    # Jaccard distance from each query to every item
    jac = np.empty((len(q_idx), N), dtype=np.float32)
    for a, i in enumerate(q_idx):
        overlap = np.zeros(N, dtype=np.float32)
        for j in np.flatnonzero(V[i]):
            r = inv[j]
            overlap[r] += np.minimum(V[i, j], V[r, j])
        jac[a] = 1 - overlap / (2 - overlap)

    final = (1 - lam) * jac + lam * dist[q_idx]
    return final[:, g_idx]
