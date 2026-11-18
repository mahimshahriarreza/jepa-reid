"""
Scoring on the MARS caches (validation or test), the same way for every model.

fingerprints(): 16 evenly spaced frames per tracklet -> per-frame summaries -> average.
score():        Rank-1 / Rank-5 / mAP, as is and camera-normalised (6 cameras), plus the
                camera-grouping check: how often a tracklet's nearest neighbour (among real
                people) comes from the same camera, next to what chance would give.
  test:       queries = query tracklets, gallery = all other test tracklets (distractors included)
  validation: every tracklet is a query against all others (same person + same camera skipped)
"""

import numpy as np

from .metrics import camera_normalise, cosine_distance, evaluate


def fingerprints(frame_fn, frames_mm, n_tracklets, T=16, chunk=128, device="cuda"):
    """frame_fn: normalised frames [N, 3, H, W] -> [N, D]. Returns numpy [n_tracklets, D]."""
    import torch

    from jepa_reid.data.gpu_augment import to_model_input

    out = []
    with torch.no_grad():
        for i in range(0, n_tracklets, chunk):
            j = min(n_tracklets, i + chunk)
            x = torch.from_numpy(np.array(frames_mm[i * T:j * T])).to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = frame_fn(to_model_input(x))
            out.append(f.float().view(j - i, T, -1).mean(dim=1).cpu())
    return torch.cat(out).numpy()


def camera_grouping(feats, pid, cam):
    """Share of real-person tracklets whose nearest neighbour is from the same camera, and the
    share expected by chance (from how many other tracklets each camera has)."""
    real = pid > 0
    f, c = feats[real].astype(np.float32), cam[real]
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
    nn = np.empty(len(f), dtype=np.int64)
    for i in range(0, len(f), 2048):                 # blocks keep memory small
        sim = f[i:i + 2048] @ f.T
        sim[np.arange(sim.shape[0]), np.arange(i, i + sim.shape[0])] = -np.inf  # not itself
        nn[i:i + 2048] = sim.argmax(axis=1)
    counts = {k: (c == k).sum() for k in np.unique(c)}
    chance = np.mean([(counts[k] - 1) / (len(c) - 1) for k in c])
    return float((c[nn] == c).mean()), float(chance)


def score(feats, pid, cam, is_query=None, grouping=True):
    if is_query is None:                    # validation: all-vs-all
        q = g = np.ones(len(pid), dtype=bool)
    else:
        q, g = is_query, ~is_query
    out = {}
    for suffix, f in (("", feats), ("_camnorm", camera_normalise(feats, cam))):
        cmc, mAP = evaluate(cosine_distance(f[q], f[g]), pid[q], pid[g], cam[q], cam[g])
        out["rank1" + suffix], out["rank5" + suffix], out["mAP" + suffix] = cmc[0], cmc[4], mAP
        if grouping:
            out["nn_same_cam" + suffix], out["nn_same_cam_chance"] = camera_grouping(f, pid, cam)
    return out


def describe(name, r):
    s = (f"{name}: Rank-1 {r['rank1']:.1%}  mAP {r['mAP']:.1%}"
         f"  | camera-normalised: Rank-1 {r['rank1_camnorm']:.1%}  mAP {r['mAP_camnorm']:.1%}")
    if "nn_same_cam" in r:
        s += f"  | NN same cam {r['nn_same_cam_camnorm']:.0%} (chance {r['nn_same_cam_chance']:.0%})"
    return s


def tracklet_fingerprints(frame_fn, train, idx, T=16, chunk=128, device="cuda"):
    """Fingerprints of TRAINING tracklets `idx` (rows of the train cache's meta), from T evenly
    spaced cached frames each. Used to find cross-camera pseudo-pairs. Returns numpy [len(idx), D]."""
    import torch

    from jepa_reid.data.gpu_augment import to_model_input

    out = []
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            block = idx[i:i + chunk]
            rows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64)
                             for s, n in zip(train["start"][block], train["length"][block])])
            uniq, inv = np.unique(rows.ravel(), return_inverse=True)
            x = torch.from_numpy(np.array(train["frames"][uniq])[inv]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = frame_fn(to_model_input(x))
            out.append(f.float().view(len(block), T, -1).mean(dim=1).cpu())
    return torch.cat(out).numpy()
