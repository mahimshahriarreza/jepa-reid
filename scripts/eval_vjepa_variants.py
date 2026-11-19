"""
Is identity information hiding in frozen V-JEPA 2.1 features? Try better readouts (no labels, no training).

One pass over the MARS test set; for each tracklet the encoder outputs 1024 tokens
(8 time steps x 16 rows x 8 columns of 16x16 patches). Two readouts:
  all     average of all 1024 tokens (what eval_vjepa_frozen.py did)
  centre  average of the central tokens only (rows 2-13, columns 2-5) -- where the person is,
          mostly excluding the background at the edges
Three post-processing options (all label-free). With --fit-on train (default) their statistics are
fitted on the TRAINING tracklets (training people only) and then applied to test -- the honest
setup. --fit-on test fits them on the test fingerprints themselves (no labels, but transductive).
  raw          as is
  standardised every feature dimension rescaled to mean 0, spread 1 (stops a few dominant
               dimensions from swamping the distances)
  whitened     PCA whitening to 256 dimensions (decorrelates and equalises the main directions)

Run from the project root (jepa-reid):
    python scripts/eval_vjepa_variants.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data.gpu_augment import to_model_input
from jepa_reid.data.mars import load_cache, load_split
from jepa_reid.eval import cosine_distance, evaluate
from jepa_reid.eval.camera_probe import camera_probe
from jepa_reid.eval.mars_eval import camera_grouping

MODELS = {
    "base": ("vjepa2_1_vit_base_384", "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"),
    "large": ("vjepa2_1_vit_large_384", "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"),
}
GRID = (8, 16, 8)            # time steps, rows, columns of output tokens for a 16x256x128 clip
ROWS, COLS = slice(2, 14), slice(2, 6)


def load_vjepa(size, device):
    hub_name, url = MODELS[size]
    out = torch.hub.load("facebookresearch/vjepa2", hub_name, pretrained=False, trust_repo=True)
    encoder = out[0] if isinstance(out, (tuple, list)) else out
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
    key = "ema_encoder" if "ema_encoder" in state else "target_encoder"
    weights = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state[key].items()}
    missing, unexpected = encoder.load_state_dict(weights, strict=False)
    print(f"Loaded {hub_name}: {len(missing)} missing / {len(unexpected)} unexpected keys")
    return encoder.to(device).eval()


@torch.no_grad()
def readouts(encoder, rows, frames_mm, T=16, size=(256, 128), chunk=16, device="cuda"):
    """rows: [n, T] frame rows of the cache, one row of T frames per tracklet.
    Returns (all-token average, centre-token average), each [n, D]."""
    allp, centre = [], []
    n = len(rows)
    for i in range(0, n, chunk):
        block = rows[i:i + chunk]
        uniq, inv = np.unique(block.ravel(), return_inverse=True)
        x = to_model_input(torch.from_numpy(np.array(frames_mm[uniq])[inv]).to(device))
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        x = x.view(len(block), T, 3, *size).permute(0, 2, 1, 3, 4)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            tok = encoder(x)
        if isinstance(tok, (list, tuple)):
            tok = tok[-1]
        tok = tok.float()
        assert tok.shape[1] == np.prod(GRID), f"unexpected token count {tok.shape[1]}"
        grid = tok.view(len(block), *GRID, -1)
        allp.append(tok.mean(dim=1).cpu())
        centre.append(grid[:, :, ROWS, COLS].mean(dim=(1, 2, 3)).cpu())
        if (i // chunk) % 200 == 0:
            print(f"  {min(i + chunk, n)}/{n} tracklets")
    return torch.cat(allp).numpy(), torch.cat(centre).numpy()


def fit_standardise(fit):
    mu, sd = fit.mean(axis=0), fit.std(axis=0) + 1e-6
    return lambda f: (f - mu) / sd


def fit_whiten(fit, k=256):
    mu = fit.mean(axis=0)
    _, s, vt = np.linalg.svd(fit - mu, full_matrices=False)
    scale = s[:k] / np.sqrt(len(fit)) + 1e-6
    return lambda f: (f - mu) @ vt[:k].T / scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base", choices=list(MODELS))
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--fit-on", default="both", choices=["train", "test", "both"])
    args = p.parse_args()

    encoder = load_vjepa(args.size, "cuda")
    test = load_cache(args.root, "test")
    pid, cam, isq = test["pid"], test["cam"], test["is_query"]
    q, g, real = isq, ~isq, pid > 0

    start = time.time()
    test_rows = np.arange(len(pid) * 16).reshape(-1, 16)               # test cache: 16 frames per tracklet
    t_all, t_centre = readouts(encoder, test_rows, test["frames"], chunk=args.chunk)
    fits = {}
    if args.fit_on in ("train", "both"):
        train, split = load_cache(args.root, "train"), load_split(args.root)
        tidx = np.nonzero(np.isin(train["pid"], split["train_pids"]))[0]   # training people only
        tr_rows = np.stack([s0 + np.linspace(0, n - 1, 16).round().astype(np.int64)
                            for s0, n in zip(train["start"][tidx], train["length"][tidx])])
        print(f"Training tracklets for fitting: {len(tidx)}")
        tr_all, tr_centre = readouts(encoder, tr_rows, train["frames"], chunk=args.chunk)
        fits["train"] = {"all tokens": tr_all, "centre tokens": tr_centre}
    if args.fit_on in ("test", "both"):
        fits["test"] = {"all tokens": t_all, "centre tokens": t_centre}
    print(f"Done in {time.time() - start:.0f} s\n")

    results = {}
    for fit_name, fit_sets in fits.items():
        print(f"--- post-processing fitted on {fit_name.upper()} fingerprints ---")
        for rname, f in (("all tokens", t_all), ("centre tokens", t_centre)):
            fit = fit_sets[rname]
            for pname, post in (("raw", lambda v: v), ("standardised", fit_standardise(fit)),
                                ("whitened", fit_whiten(fit))):
                x = post(f).astype(np.float64)
                d = cosine_distance(x[q], x[g])
                cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
                cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
                nn, _ = camera_grouping(x, pid, cam)
                probe, _ = camera_probe(x[real], cam[real], pid[real])
                r = dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]),
                         mAP_cross=float(mAP_x), nn_same_cam=nn, probe=probe)
                results[f"fit {fit_name} / {rname} / {pname}"] = r
                print(f"{rname:14s} {pname:13s} R1 {r['rank1']:5.1%}  mAP {r['mAP']:5.1%}  "
                      f"x-cam R1 {r['rank1_cross']:5.1%}  x-cam mAP {r['mAP_cross']:5.1%}  "
                      f"NN same cam {nn:4.0%}  probe {probe:4.0%}")
        print()

    print("Reference: raw pixels R1 8.6% / mAP 3.8%; Temporal LeJEPA + contrastive R1 36.0% / mAP 18.9% "
          "(x-cam 41.2% / 21.9%)")
    out = Path(f"outputs/vjepa21_{args.size}_variants.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out}")

if __name__ == "__main__":
    main()
