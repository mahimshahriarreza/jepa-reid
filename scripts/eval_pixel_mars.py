"""
Raw-pixel floor on MARS (validation and test): 16x32 thumbnails averaged over 16 frames.
Every learned model must beat this.

Run from the project root (jepa-reid):
    python scripts/eval_pixel_mars.py
"""

import argparse

import torch.nn.functional as F

from jepa_reid.data.mars import load_cache
from jepa_reid.eval.mars_eval import describe, fingerprints, score


def pixels(x):
    return F.interpolate(x, size=(32, 16), mode="area").flatten(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    args = p.parse_args()
    for name in ("val", "test"):
        c = load_cache(args.root, name)
        feats = fingerprints(pixels, c["frames"], len(c["pid"]))
        r = score(feats, c["pid"], c["cam"], c.get("is_query"))
        print(describe(f"raw pixels, {name}", r))


if __name__ == "__main__":
    main()
