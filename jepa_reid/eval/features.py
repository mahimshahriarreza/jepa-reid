"""
Clip fingerprints straight from the in-memory frame cache (fast), plus effective rank.
Used by the training script and the diagnostic script, so both measure the same way.
"""

import torch

from jepa_reid.data.frame_cache import even_frames
from jepa_reid.data.gpu_augment import to_model_input


@torch.no_grad()
def fingerprints_from_cache(frame_fn, frames, cache, clip_idx, num_frames=16, chunk=32):
    """frame_fn: [N, 3, H, W] normalised frames -> [N, D].
    Fingerprint = mean of the summaries of `num_frames` evenly spaced frames. Returns [C, D] (float, on GPU)."""
    idx = even_frames(cache, clip_idx, num_frames)            # [C, T]
    out = []
    for i in range(0, len(idx), chunk):
        block = idx[i:i + chunk]
        x = to_model_input(frames[block.flatten().to(frames.device)])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = frame_fn(x)
        out.append(f.float().view(len(block), num_frames, -1).mean(dim=1))
    return torch.cat(out)


def effective_rank(feats):
    """How many directions the features really use (1 = total collapse, max = feature size)."""
    f = feats - feats.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(f.float())
    p = s / s.sum()
    return torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
