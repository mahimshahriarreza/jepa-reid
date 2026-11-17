"""
EXP-001: raw-pixel "floor" baseline on iLIDS-VID.

Fingerprint = each frame shrunk to a 16x32 thumbnail, averaged over the 16 frames,
flattened into 1,536 numbers. No learning. Scored with the standard protocol:
query = camera 1, gallery = camera 2, averaged over the 10 official splits.

Run from the project root (jepa-reid):
    python scripts/eval_pixel_baseline.py
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data import ClipDataset, build_clips, load_split
from jepa_reid.eval import camera_normalise, cosine_distance, evaluate
from jepa_reid.eval.extract import extract_features


def pixel_fingerprint(clips):
    """[B, T, 3, 128, 64] -> [B, 3*32*16]"""
    B, T, C, H, W = clips.shape
    small = F.interpolate(clips.reshape(B * T, C, H, W), size=(32, 16), mode="area")
    return small.reshape(B, T, -1).mean(dim=1)  # average over time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/ilids-vid")
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rank1, rank5, maps = [], [], []
    rank1_n, maps_n = [], []  # camera-normalised
    start = time.time()
    for s in range(args.splits):
        _, test_people = load_split(args.root, s)
        clips = build_clips(args.root, test_people)
        query = [c for c in clips if c[2] == 0]    # camera 1
        gallery = [c for c in clips if c[2] == 1]  # camera 2

        qf, qp, qc = extract_features(pixel_fingerprint, ClipDataset(query, train=False),
                                      num_workers=args.workers, device=device)
        gf, gp, gc = extract_features(pixel_fingerprint, ClipDataset(gallery, train=False),
                                      num_workers=args.workers, device=device)
        cmc, mAP = evaluate(cosine_distance(qf, gf), qp, gp, qc, gc)
        rank1.append(cmc[0]); rank5.append(cmc[4]); maps.append(mAP)

        # Camera-normalised: subtract each camera's average fingerprint
        feats = camera_normalise(np.concatenate([qf, gf]), np.concatenate([qc, gc]))
        qn, gn = feats[:len(qf)], feats[len(qf):]
        cmc_n, mAP_n = evaluate(cosine_distance(qn, gn), qp, gp, qc, gc)
        rank1_n.append(cmc_n[0]); maps_n.append(mAP_n)
        print(f"split {s}: Rank-1 {cmc[0]:.1%}  Rank-5 {cmc[4]:.1%}  mAP {mAP:.1%}  "
              f"| camera-normalised: Rank-1 {cmc_n[0]:.1%}  mAP {mAP_n:.1%}")

    print(f"\nPixel baseline over {args.splits} splits ({time.time() - start:.0f} s):")
    print(f"  Rank-1 {np.mean(rank1):.1%} ± {np.std(rank1):.1%}")
    print(f"  Rank-5 {np.mean(rank5):.1%} ± {np.std(rank5):.1%}")
    print(f"  mAP    {np.mean(maps):.1%} ± {np.std(maps):.1%}")
    print(f"  camera-normalised: Rank-1 {np.mean(rank1_n):.1%} ± {np.std(rank1_n):.1%}, "
          f"mAP {np.mean(maps_n):.1%} ± {np.std(maps_n):.1%}")
    print(f"  (chance Rank-1 with {len(query)} people: {1 / len(query):.2%})")


if __name__ == "__main__":
    main()
