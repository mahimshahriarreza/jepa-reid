"""
Camera analysis on the MARS test set, for raw pixels and any number of checkpoints
(LeJEPA or Temporal LeJEPA -- detected automatically):

  1. Retrieval, standard protocol vs CROSS-CAMERA-ONLY (every same-camera gallery tracklet removed)
  2. Camera probe: a linear classifier predicts the camera from frozen fingerprints
     (trained on half of the people, tested on the other half)
  3. Nearest-neighbour camera grouping (as in training logs)

Nothing here is used to choose models: it only analyses checkpoints already chosen on validation.

Run from the project root (jepa-reid):
    python scripts/analyze_camera.py outputs/runs/mars_lejepa_tiny/best_val.pt outputs/runs/mars_temporal_tiny/best_val.pt
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from jepa_reid.data.mars import load_cache
from jepa_reid.eval import cosine_distance, evaluate
from jepa_reid.eval.camera_probe import camera_probe
from jepa_reid.eval.mars_eval import camera_grouping, fingerprints
from jepa_reid.models import vit_small, vit_tiny
from jepa_reid.models.lejepa import LeJEPA
from jepa_reid.models.split_lejepa import SplitTemporalLeJEPA
from jepa_reid.models.temporal_lejepa import TemporalLeJEPA


def pixels(x):
    return F.interpolate(x, size=(32, 16), mode="area").flatten(1)


def load_encoder(path, device):
    ckpt = torch.load(path, map_location=device)
    a = ckpt["args"]
    enc = vit_tiny() if a["model"] == "tiny" else vit_small()
    if a.get("split"):  # Split Temporal LeJEPA: identity head or encoder, by checkpoint name
        model = SplitTemporalLeJEPA(enc, a["n_ctx"], a["n_tgt"], a.get("id_dim", 128), a.get("mo_dim", 64),
                                    pred_depth=a.get("pred_depth", 2))
        model.load_state_dict(ckpt["model"])
        model = model.to(device).eval()
        use_id = "encoder" not in Path(path).name
        fn = model.identity_fingerprint if use_id else model.encoder
        return fn, f"Split ({Path(path).parent.name}, {'identity' if use_id else 'encoder'}, epoch {ckpt['epoch']})"
    if "n_ctx" in a:  # Temporal LeJEPA checkpoint
        model, kind = TemporalLeJEPA(enc, a["n_ctx"], a["n_tgt"], pred_depth=a.get("pred_depth", 2)), "Temporal LeJEPA"
    else:
        model, kind = LeJEPA(enc), "LeJEPA"
    model.load_state_dict(ckpt["model"])
    return model.encoder.to(device).eval(), f"{kind} ({Path(path).parent.name}, epoch {ckpt['epoch']})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*")
    p.add_argument("--root", default="data/mars")
    p.add_argument("--out", default="outputs/camera_analysis.json")
    args = p.parse_args()
    device = "cuda"

    test = load_cache(args.root, "test")
    pid, cam, isq = test["pid"], test["cam"], test["is_query"]
    q, g = isq, ~isq
    real = pid > 0

    models = [("raw pixels", pixels)]
    for path in args.checkpoints:
        enc, name = load_encoder(path, device)
        models.append((name, enc))

    results = {}
    for name, fn in models:
        f = fingerprints(fn, test["frames"], len(pid))
        d = cosine_distance(f[q], f[g])
        cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
        cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
        nn, chance_nn = camera_grouping(f, pid, cam)
        acc, chance_probe = camera_probe(f[real], cam[real], pid[real])
        results[name] = dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]), mAP_cross=float(mAP_x),
                             nn_same_cam=nn, nn_chance=chance_nn, probe_acc=acc, probe_chance=chance_probe)
        print(f"\n=== {name} ===")
        print(f"  standard retrieval:     Rank-1 {cmc[0]:.1%}  mAP {mAP:.1%}")
        print(f"  cross-camera only:      Rank-1 {cmc_x[0]:.1%}  mAP {mAP_x:.1%}")
        print(f"  NN from same camera:    {nn:.0%}  (chance {chance_nn:.0%})")
        print(f"  camera probe accuracy:  {acc:.0%}  (chance {chance_probe:.0%})")

    print("\n=== Summary ===")
    print(f"  {'model':48s} {'R1':>6s} {'mAP':>6s} {'R1 x-cam':>9s} {'mAP x-cam':>10s} {'NN same':>8s} {'probe':>6s}")
    for name, r in results.items():
        print(f"  {name[:48]:48s} {r['rank1']:6.1%} {r['mAP']:6.1%} {r['rank1_cross']:9.1%} {r['mAP_cross']:10.1%} "
              f"{r['nn_same_cam']:8.0%} {r['probe_acc']:6.0%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
