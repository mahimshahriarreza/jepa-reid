"""
Re-ID scoring: distances between fingerprints, then Rank-k (CMC) and mAP.

Uses only numpy, so it can be tested without a GPU or any model.
"""

import numpy as np


def cosine_distance(query, gallery):
    """Distance between every query and every gallery fingerprint.

    query: [Nq, D], gallery: [Ng, D]  ->  [Nq, Ng], values in [0, 2], 0 = identical direction.
    Cosine ignores the length of a fingerprint and compares only its direction,
    which is the standard choice for learned embeddings.
    """
    q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-12)
    g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-12)
    return 1.0 - q @ g.T


def evaluate(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=20, cross_camera_only=False):
    """Standard re-ID evaluation.

    For each query, sort the gallery from closest to farthest and check where
    the correct person appears. Gallery clips of the same person from the SAME
    camera as the query are skipped (matching within one camera is too easy).

    cross_camera_only=True skips EVERY gallery clip from the query's camera (not just the same
    person's), so a query can only be matched in other cameras: the purest re-ID test.

    Returns (cmc, mAP):
      cmc[k-1] = fraction of queries whose correct match is in the top k (Rank-k)
      mAP      = mean over queries of average precision (rewards ranking ALL correct matches high)
    """
    q_pids, g_pids = np.asarray(q_pids), np.asarray(g_pids)
    q_camids, g_camids = np.asarray(q_camids), np.asarray(g_camids)
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)

    all_cmc, all_ap = [], []
    for i in range(num_q):
        order = np.argsort(distmat[i])                     # gallery indices, closest first
        if cross_camera_only:
            keep = g_camids[order] != q_camids[i]
        else:
            keep = ~((g_pids[order] == q_pids[i]) & (g_camids[order] == q_camids[i]))
        matches = (g_pids[order] == q_pids[i])[keep]       # True where the ranked clip is the right person
        if not matches.any():
            continue                                       # this person isn't in the gallery: can't be scored

        cmc = matches.cumsum()
        cmc[cmc > 1] = 1                                   # 1 from the first correct hit onwards
        cmc = cmc[:max_rank]
        if len(cmc) < max_rank:                            # fewer gallery clips left after skipping:
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")  # pad with the last value
        all_cmc.append(cmc)

        hits = matches.cumsum()
        precision_at_hits = hits[matches] / (np.flatnonzero(matches) + 1)
        all_ap.append(precision_at_hits.mean())

    assert all_cmc, "no query had a match in the gallery"
    return np.mean(all_cmc, axis=0), float(np.mean(all_ap))


def camera_normalise(feats, cams):
    """Subtract each camera's average fingerprint from that camera's fingerprints.

    The part of a fingerprint that every clip from one camera shares ("what this camera
    looks like") is removed; what remains is what makes each clip different from a typical
    clip of its camera -- hopefully mostly the person.
    Uses camera IDs (recording metadata), never identity labels. The averages are taken
    over the clips being evaluated (no labels needed).
    """
    feats = np.asarray(feats, dtype=np.float64).copy()
    cams = np.asarray(cams)
    for c in np.unique(cams):
        feats[cams == c] -= feats[cams == c].mean(axis=0)
    return feats
