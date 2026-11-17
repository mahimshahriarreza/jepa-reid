"""
Do fingerprints group by PERSON (good for re-ID) or by CAMERA (the shortcut)?

Given fingerprints for clips with person ids and camera ids, measures:
  1. Average cosine distance for three kinds of pairs:
       same person, different camera   <- re-ID needs these CLOSE
       different person, same camera   <- the shortcut makes these close
       different person, different camera
  2. Nearest-neighbour camera purity: for each clip, is its closest other clip
     from the same camera? With 2 cameras and no camera bias this is ~50%.
     Near 100% = fingerprints are organised by camera.
  3. Same-person rate: for each clip, is its closest other clip the same person
     (who is always in the OTHER camera)? This is re-ID Rank-1 searched over everything.
Numpy only.
"""

import numpy as np

from .metrics import cosine_distance


def shortcut_report(feats, pids, cams):
    feats, pids, cams = np.asarray(feats, dtype=np.float64), np.asarray(pids), np.asarray(cams)
    d = cosine_distance(feats, feats)
    n = len(pids)
    same_p = pids[:, None] == pids[None, :]
    same_c = cams[:, None] == cams[None, :]
    off_diag = ~np.eye(n, dtype=bool)

    groups = {
        "same person, other camera": same_p & ~same_c,
        "other person, same camera": ~same_p & same_c & off_diag,
        "other person, other camera": ~same_p & ~same_c,
    }
    mean_dist = {k: float(d[m].mean()) for k, m in groups.items()}

    d_nn = d.copy()
    np.fill_diagonal(d_nn, np.inf)
    nn = d_nn.argmin(axis=1)
    return {
        "mean_dist": mean_dist,
        "nn_same_camera": float((cams[nn] == cams).mean()),
        "nn_same_person": float((pids[nn] == pids).mean()),
    }
