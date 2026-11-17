"""
Test the shortcut hypothesis: do fingerprints encode the camera instead of the person?
Each model is scored twice: fingerprints as they are, and camera-normalised
(each camera's average fingerprint subtracted).

Compares raw pixels, an untrained network, and any number of checkpoints,
on the test people of one split.

Run from the project root (jepa-reid):
    python scripts/diagnose_shortcut.py outputs/runs/lejepa_tiny_s0/checkpoint.pt
    python scripts/diagnose_shortcut.py outputs/runs/<run>/checkpoint_ep030.pt outputs/runs/<run>/checkpoint_ep100.pt
    python scripts/diagnose_shortcut.py --masked      # same, with backgrounds greyed out (needs make_masks.py first)
"""

import argparse

import torch
import torch.nn.functional as F

from jepa_reid.data import load_split
from jepa_reid.data.frame_cache import load_frame_cache, select_clips
from jepa_reid.eval.features import fingerprints_from_cache
from jepa_reid.eval import camera_normalise, cosine_distance, evaluate
from jepa_reid.eval.shortcut import shortcut_report
from jepa_reid.models import vit_small, vit_tiny
from jepa_reid.models.lejepa import LeJEPA


def pixels(x):
    return F.interpolate(x, size=(32, 16), mode="area").flatten(1)  # same as EXP-001


def load_encoder(path, device):
    ckpt = torch.load(path, map_location=device)
    enc = vit_tiny() if ckpt["args"]["model"] == "tiny" else vit_small()
    model = LeJEPA(enc)
    model.load_state_dict(ckpt["model"])
    return model.encoder.to(device).eval(), ckpt.get("epoch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="*", help="checkpoint .pt files to analyse")
    p.add_argument("--root", default="data/ilids-vid")
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--masked", action="store_true",
                   help="grey out the background using data/ilids-vid/masks_cache.pt")
    args = p.parse_args()
    device = "cuda"
    torch.manual_seed(0)

    cache = load_frame_cache(args.root)
    frames = cache["frames"].to(device)
    if args.masked:
        mask = torch.load(f"{args.root}/masks_cache.pt")["mask"].to(device)    # [F, 1, H, W]
        frames = torch.where(mask, frames, torch.full_like(frames, 128))      # background -> mid-grey
        print("Background greyed out using person masks")
    _, test_people = load_split(args.root, args.split)
    clips = select_clips(cache, test_people)
    pids, cams = cache["pid"][clips].numpy(), cache["cam"][clips].numpy()

    models = [("raw pixels", pixels), ("untrained ViT-Tiny", vit_tiny().to(device).eval())]
    for path in args.checkpoints:
        enc, epoch = load_encoder(path, device)
        models.append((f"{path} (epoch {epoch})", enc))

    q, g = cams == 0, cams == 1
    summary = []
    for name, fn in models:
        raw = fingerprints_from_cache(fn, frames, cache, clips).cpu().numpy()
        print(f"\n=== {name} ===")
        for label, feats in (("as is", raw), ("camera-normalised", camera_normalise(raw, cams))):
            cmc, mAP = evaluate(cosine_distance(feats[q], feats[g]), pids[q], pids[g], cams[q], cams[g])
            r = shortcut_report(feats, pids, cams)
            md = r["mean_dist"]
            print(f"  [{label}]  Rank-1 {cmc[0]:.1%}  Rank-5 {cmc[4]:.1%}  mAP {mAP:.1%}")
            for k, v in md.items():
                print(f"    mean distance, {k:28s}: {v:.3f}")
            closer = md["other person, same camera"] < md["same person, other camera"]
            print(f"    different people in the same camera are {'CLOSER' if closer else 'farther'} "
                  f"than the same person across cameras -> {'camera' if closer else 'person'}-organised")
            print(f"    nearest neighbour from the same camera: {r['nn_same_camera']:.0%}  (no camera bias = ~50%)")
            summary.append((name, label, cmc[0], mAP, r["nn_same_camera"]))

    print("\n=== Summary ===")
    print(f"  {'model':45s} {'fingerprints':18s} {'Rank-1':>7s} {'mAP':>7s} {'NN same cam':>12s}")
    for name, label, r1, mAP, nn in summary:
        print(f"  {name[-45:]:45s} {label:18s} {r1:7.1%} {mAP:7.1%} {nn:12.0%}")

if __name__ == "__main__":
    main()
