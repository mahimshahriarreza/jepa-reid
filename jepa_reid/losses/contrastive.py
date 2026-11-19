"""
Cross-camera contrastive learning on pseudo-pairs (shared by the training scripts).
"""

import numpy as np
import torch
import torch.nn.functional as F


def orient_and_group(pairs, cams):
    """Put the smaller camera first in every pair; camera-pair id = 10 * cam_a + cam_b (e.g. 14 = cam1<->cam4).
    pairs: [P, 2] row indices; cams: camera of every row."""
    c = cams[pairs]
    pairs = np.where((c[:, 0] > c[:, 1])[:, None], pairs[:, ::-1], pairs)
    c = cams[pairs]
    return pairs, c[:, 0] * 10 + c[:, 1]


def sample_pairs(pairs, group, n_groups, per_group, rng):
    """Pick camera pairs (more likely if they have more pseudo-pairs), then pseudo-pairs within each,
    without repeats. Returns (chosen pairs [P, 2], their camera-pair id [P])."""
    ids, counts = np.unique(group, return_counts=True)
    g = rng.choice(ids, size=min(n_groups, len(ids)), replace=False, p=counts / counts.sum())
    chosen = [rng.choice(np.nonzero(group == x)[0], size=min(per_group, int((group == x).sum())), replace=False)
              for x in g]
    idx = np.concatenate(chosen)
    return pairs[idx], group[idx]


def info_nce(za, zp, group, tau):
    """Symmetric InfoNCE: each tracklet must pick its own partner among all partners from the SAME two
    cameras (other camera pairs are masked out, so the camera can't be used to tell people apart)."""
    za, zp = F.normalize(za, dim=1), F.normalize(zp, dim=1)
    logits = za @ zp.T / tau
    same_cams = group[:, None] == group[None, :]
    logits = logits.masked_fill(~same_cams, float("-inf"))
    target = torch.arange(len(za), device=za.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
