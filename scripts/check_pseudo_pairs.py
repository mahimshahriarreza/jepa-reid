"""
How good are cross-camera pseudo-pairs on the TRAINING people (validation people excluded)?

For raw pixels and each checkpoint: fingerprint every training tracklet (16 evenly spaced cached
frames), find cross-camera mutual nearest neighbours, and grade them with the true labels
(grading only -- the labels are never used to form pairs). Done with and without camera
normalisation. Also reports what random cross-camera pairs would score.

Run from the project root (jepa-reid):
    python scripts/check_pseudo_pairs.py outputs/runs/mars_lejepa_tiny/best_val.pt outputs/runs/mars_temporal_tiny/best_val.pt
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data.gpu_augment import to_model_input
from jepa_reid.data.mars import load_cache, load_split
from jepa_reid.eval import camera_normalise
from jepa_reid.eval.pseudo_pairs import (chance_precision, cross_camera_mutual_nn, cross_camera_pairs_with_margin,
                                         grade_pairs)


def pixels(x):
    return F.interpolate(x, size=(32, 16), mode="area").flatten(1)


def load_encoder(path, device):
    from jepa_reid.models import vit_small, vit_tiny
    from jepa_reid.models.lejepa import LeJEPA
    from jepa_reid.models.temporal_lejepa import TemporalLeJEPA

    ckpt = torch.load(path, map_location=device)
    a = ckpt["args"]
    enc = vit_tiny() if a["model"] == "tiny" else vit_small()
    if "n_ctx" in a:
        model, kind = TemporalLeJEPA(enc, a["n_ctx"], a["n_tgt"], pred_depth=a.get("pred_depth", 2)), "Temporal LeJEPA"
    else:
        model, kind = LeJEPA(enc), "LeJEPA"
    model.load_state_dict(ckpt["model"])
    return model.encoder.to(device).eval(), kind


@torch.no_grad()
def tracklet_fingerprints(fn, train, idx, T=16, chunk=128, device="cuda"):
    """Fingerprints of training tracklets `idx`, from T evenly spaced cached frames each."""
    out = []
    for i in range(0, len(idx), chunk):
        block = idx[i:i + chunk]
        rows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64)
                         for s, n in zip(train["start"][block], train["length"][block])])
        uniq, inv = np.unique(rows.ravel(), return_inverse=True)
        x = torch.from_numpy(np.array(train["frames"][uniq])[inv]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = fn(to_model_input(x))
        out.append(f.float().view(len(block), T, -1).mean(dim=1).cpu())
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--root", default="data/mars")
    args = p.parse_args()
    device = "cuda"

    train, split = load_cache(args.root, "train"), load_split(args.root)
    idx = np.nonzero(np.isin(train["pid"], split["train_pids"]))[0]   # training people only
    pids, cams = train["pid"][idx], train["cam"][idx]
    print(f"{len(idx)} training tracklets, {len(np.unique(pids))} people. "
          f"Random cross-camera pairs are correct {chance_precision(pids, cams):.2%} of the time.")

    models = [("raw pixels", pixels)]
    for path in args.checkpoints:
        enc, kind = load_encoder(path, device)
        models.append((kind, enc))

    for name, fn in models:
        raw = tracklet_fingerprints(fn, train, idx)
        print(f"\n=== {name} ===")
        for label, f in (("as is", raw), ("camera-normalised", camera_normalise(raw, cams))):
            pairs, sims = cross_camera_mutual_nn(f, cams)
            print(f"  [{label}] {len(pairs)} cross-camera mutual-nearest-neighbour pairs")
            for g in grade_pairs(pairs, sims, pids, fractions=(1.0, 0.75, 0.5, 0.25)):
                print(f"    by similarity, top {g['fraction']:.0%}: {g['pairs']:5d} pairs, "
                      f"{g['precision']:.0%} correct, covering {g['people']} people")
            pairs_m, _, margins = cross_camera_pairs_with_margin(f, cams)
            for g in grade_pairs(pairs_m, margins, pids, fractions=(0.75, 0.5, 0.25)):
                print(f"    by margin,     top {g['fraction']:.0%}: {g['pairs']:5d} pairs, "
                      f"{g['precision']:.0%} correct, covering {g['people']} people")


if __name__ == "__main__":
    main()
