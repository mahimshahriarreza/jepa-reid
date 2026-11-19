"""
Frozen V-JEPA 2.1 on the MARS test set -- no training at all.

V-JEPA 2.1 (Meta, 2026) is a video world model pretrained on large amounts of general video.
Here it is used exactly as released: each test tracklet's 16 frames go in as one clip, the output
tokens are averaged into a fingerprint, and the same analysis as our models is run:
standard + cross-camera-only retrieval, camera probe, same-camera nearest neighbours, and
camera-normalised scores.

Loading: the architecture comes from PyTorch Hub (facebookresearch/vjepa2); the weights are
downloaded from Meta's public link (the hub's own download address is a testing placeholder).
Needs: pip install timm einops

Run from the project root (jepa-reid):
    python scripts/eval_vjepa_frozen.py                    # ViT-B/16 (80M parameters)
    python scripts/eval_vjepa_frozen.py --size large       # ViT-L/16 (300M), if memory allows
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data.gpu_augment import to_model_input
from jepa_reid.data.mars import load_cache
from jepa_reid.eval import camera_normalise, cosine_distance, evaluate
from jepa_reid.eval.camera_probe import camera_probe
from jepa_reid.eval.mars_eval import camera_grouping

MODELS = {
    "base": ("vjepa2_1_vit_base_384", "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"),
    "large": ("vjepa2_1_vit_large_384", "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"),
}


def load_vjepa(size, device):
    hub_name, url = MODELS[size]
    out = torch.hub.load("facebookresearch/vjepa2", hub_name, pretrained=False, trust_repo=True)
    encoder = out[0] if isinstance(out, (tuple, list)) else out          # hub returns (encoder, predictor)
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
    key = "ema_encoder" if "ema_encoder" in state else "target_encoder"
    weights = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state[key].items()}
    missing, unexpected = encoder.load_state_dict(weights, strict=False)
    print(f"Loaded {hub_name} ({key}): {sum(p.numel() for p in encoder.parameters()) / 1e6:.0f}M parameters, "
          f"{len(missing)} missing / {len(unexpected)} unexpected keys")
    if missing:
        print(f"  WARNING: missing keys, e.g. {missing[:5]} -- results may not reflect the pretrained model")
    return encoder.to(device).eval()


def tokens_to_fingerprint(out):
    """The encoder may return a tensor of tokens [B, N, D] or a list of layer outputs; average tokens."""
    if isinstance(out, (list, tuple)):
        out = out[-1]
    return out.mean(dim=1) if out.dim() == 3 else out


@torch.no_grad()
def vjepa_fingerprints(encoder, frames_mm, n, T=16, size=(256, 128), chunk=16, device="cuda"):
    feats, shown = [], False
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        x = torch.from_numpy(np.array(frames_mm[i * T:j * T])).to(device)       # [B*T, 3, 128, 64] uint8
        x = to_model_input(x)                                                    # ImageNet normalisation
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)    # -> 256x128
        x = x.view(j - i, T, 3, *size).permute(0, 2, 1, 3, 4)                    # [B, 3, T, H, W] video clip
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = encoder(x)
        if not shown:
            shape = [tuple(o.shape) for o in out] if isinstance(out, (list, tuple)) else tuple(out.shape)
            print(f"  encoder input {tuple(x.shape)} -> output {shape}")
            shown = True
        feats.append(tokens_to_fingerprint(out).float().cpu())
        if (i // chunk) % 100 == 0:
            print(f"  {j}/{n} tracklets")
    return torch.cat(feats).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base", choices=list(MODELS))
    p.add_argument("--chunk", type=int, default=16, help="tracklets per batch (lower if out of memory)")
    args = p.parse_args()
    device = "cuda"

    encoder = load_vjepa(args.size, device)
    test = load_cache(args.root, "test")
    pid, cam, isq = test["pid"], test["cam"], test["is_query"]
    q, g, real = isq, ~isq, pid > 0

    start = time.time()
    f = vjepa_fingerprints(encoder, test["frames"], len(pid), chunk=args.chunk)
    print(f"Fingerprints for {len(pid)} tracklets in {time.time() - start:.0f} s, size {f.shape[1]}")

    res = {}
    for label, feats in (("as is", f), ("camera-normalised", camera_normalise(f, cam))):
        d = cosine_distance(feats[q], feats[g])
        cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
        cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
        nn, chance = camera_grouping(feats, pid, cam)
        res[label] = dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]),
                          mAP_cross=float(mAP_x), nn_same_cam=nn)
        print(f"\n[{label}]")
        print(f"  standard retrieval:   Rank-1 {cmc[0]:.1%}  mAP {mAP:.1%}")
        print(f"  cross-camera only:    Rank-1 {cmc_x[0]:.1%}  mAP {mAP_x:.1%}")
        print(f"  NN from same camera:  {nn:.0%}  (chance {chance:.0%})")
    acc, chance_p = camera_probe(f[real], cam[real], pid[real])
    res["probe_acc"], res["probe_chance"] = acc, chance_p
    print(f"\ncamera probe accuracy: {acc:.0%}  (chance {chance_p:.0%})")
    print("\nFor comparison (as is): Temporal LeJEPA 33.9% / 17.3%, cross-camera 39.8% / 20.5%, probe 76%")

    out = Path(f"outputs/vjepa21_{args.size}_frozen.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
