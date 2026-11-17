"""
Test the shortcut hypothesis: do fingerprints encode the camera instead of the person?

Compares raw pixels, an untrained network, and any number of checkpoints,
on the test people of one split.

Run from the project root (jepa-reid):
    python scripts/diagnose_shortcut.py outputs/runs/lejepa_tiny_s0/checkpoint.pt
    python scripts/diagnose_shortcut.py outputs/runs/<run>/checkpoint_ep030.pt outputs/runs/<run>/checkpoint_ep100.pt
"""

import argparse

import torch
import torch.nn.functional as F

from jepa_reid.data import load_split
from jepa_reid.data.frame_cache import load_frame_cache, select_clips
from jepa_reid.eval.features import fingerprints_from_cache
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
    args = p.parse_args()
    device = "cuda"
    torch.manual_seed(0)

    cache = load_frame_cache(args.root)
    frames = cache["frames"].to(device)
    _, test_people = load_split(args.root, args.split)
    clips = select_clips(cache, test_people)
    pids, cams = cache["pid"][clips].numpy(), cache["cam"][clips].numpy()

    models = [("raw pixels", pixels), ("untrained ViT-Tiny", vit_tiny().to(device).eval())]
    for path in args.checkpoints:
        enc, epoch = load_encoder(path, device)
        models.append((f"{path} (epoch {epoch})", enc))

    for name, fn in models:
        feats = fingerprints_from_cache(fn, frames, cache, clips).cpu().numpy()
        r = shortcut_report(feats, pids, cams)
        md = r["mean_dist"]
        print(f"\n=== {name} ===")
        for k, v in md.items():
            print(f"  mean distance, {k:28s}: {v:.3f}")
        verdict = ("CAMERA-organised (shortcut)" if md["other person, same camera"] < md["same person, other camera"]
                   else "person-organised")
        print(f"  -> different people in the same camera are "
              f"{'CLOSER' if verdict.startswith('CAMERA') else 'farther'} than the same person across cameras: {verdict}")
        print(f"  nearest neighbour from the same camera: {r['nn_same_camera']:.0%}  (no camera bias = ~50%)")
        print(f"  nearest neighbour is the same person:   {r['nn_same_person']:.1%}")


if __name__ == "__main__":
    main()
