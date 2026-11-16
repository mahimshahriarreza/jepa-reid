"""
Run any "fingerprint function" over a dataset and collect the results.

A fingerprint function takes a batch of clips [B, T, 3, H, W] and returns [B, D].
Today it's raw pixels; later it will be our trained LeJEPA / Temporal LeJEPA encoder.
Keeping this generic means every model is scored by exactly the same code.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()  # testing only: no learning, so skip the bookkeeping learning needs
def extract_features(fingerprint_fn, dataset, batch_size=16, num_workers=0, device="cuda"):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats, pids, camids = [], [], []
    for clips, pid, cam in loader:
        feats.append(fingerprint_fn(clips.to(device)).float().cpu())
        pids.append(pid)
        camids.append(cam)
    return torch.cat(feats).numpy(), torch.cat(pids).numpy(), torch.cat(camids).numpy()
