"""
Diagnostic: did cut-out pretraining make V-JEPA worse at PEOPLE, or only worse at pictures WITH a background?

The readout check during pretraining scores normal MARS crops (with background). The model was trained only on
people on flat grey, so a falling readout has two possible causes:
  1. it lost identity information (a new shortcut, e.g. the silhouette's shape), or
  2. it only got worse at cluttered scenes it no longer sees in training (a test mismatch).
This script scores each checkpoint twice -- on normal MARS validation crops and on MARS validation CUT-OUTS (same
DeepLabV3 masks, same flat grey) -- with the same label-free readout (centre regions + whitening fitted on 1,000
MARS training clips of the same kind). If the cut-out score also falls, it is cause 1; if it holds, cause 2.

MARS validation masks are computed once with DeepLabV3 and saved to outputs/diag/val_masks.npy.

Run from the project root (jepa-reid):
    python scripts/diagnose_cutout_readout.py --ckpts original outputs/runs/vjepa_cutout_pretrain/best_readout.pt outputs/runs/vjepa_cutout_pretrain/last.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data.clip_augment import plain_clips
from jepa_reid.data.gpu_augment import normalise
from jepa_reid.data.ilidsvid import MEAN
from jepa_reid.data.mars import load_cache
from jepa_reid.eval.mars_eval import describe, score
from jepa_reid.eval.vjepa_report import centre_pooled, fit_whitening
from jepa_reid.models.vjepa import CENTRE_REGIONS, CLIP_FRAMES, encode_regions, load_vjepa

T = CLIP_FRAMES


def keep_target(m):
    """Keep only the person in the middle of the crop (same rule as build_web_cutouts.py)."""
    h, w = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m >= 128).astype(np.uint8), connectivity=8)
    if n <= 2:
        return m
    band = np.zeros((h, w), bool)
    band[int(h * 0.1):int(h * 0.9), int(w * 0.3):int(w * 0.7)] = True
    inside = np.bincount(lab[band].ravel(), minlength=n)
    inside[0] = 0
    keep = np.zeros(n, bool)
    keep[int(inside.argmax())] = True
    keep |= (inside >= 0.5 * stats[:, cv2.CC_STAT_AREA]) & (np.arange(n) > 0)
    k = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
    return (m * k).astype(np.uint8)


@torch.no_grad()
def deeplab_masks(frames_u8, device, batch=96):
    """frames uint8 [N, 3, 256, 128] -> person masks uint8 [N, 1, 128, 64]."""
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
    seg = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1).to(device).eval()
    out = []
    for i in range(0, len(frames_u8), batch):
        x = torch.from_numpy(np.asarray(frames_u8[i:i + batch])).to(device).float() / 255
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            p = seg(normalise(x))["out"].float().softmax(dim=1)[:, 15:16]
        p = F.interpolate(p, size=(128, 64), mode="area")
        m = (p * 255).round().to(torch.uint8).cpu().numpy()
        out.append(np.stack([keep_target(mm[0])[None] for mm in m]))
    del seg
    torch.cuda.empty_cache()
    return np.concatenate(out)


def cutout(frames_u8, masks_u8):
    """[B, T, 3, 256, 128] uint8 + [B, T, 1, 128, 64] uint8 -> person on flat grey, uint8."""
    x = frames_u8.float() / 255
    B, Tt = masks_u8.shape[:2]
    m = F.interpolate(masks_u8.float().flatten(0, 1) / 255, size=x.shape[-2:], mode="bilinear",
                      align_corners=False).view(B, Tt, 1, *x.shape[-2:])
    grey = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    return ((x * m + grey * (1 - m)) * 255).round().to(torch.uint8)


@torch.no_grad()
def readout(encoder, val_f, val_m, tr_f, tr_m, val, cut, device, chunk=32):
    def tokens(F_, M_):
        out = []
        for i in range(0, len(F_), chunk):
            f = torch.from_numpy(F_[i:i + chunk]).to(device)
            if cut:
                f = cutout(f, torch.from_numpy(M_[i:i + chunk]).to(device))
            out.append(encode_regions(encoder, plain_clips(f)))
        return torch.cat(out)
    mu, w = fit_whitening(centre_pooled(tokens(tr_f, tr_m), CENTRE_REGIONS), 256)
    f = ((centre_pooled(tokens(val_f, val_m), CENTRE_REGIONS) - mu) @ w).cpu().numpy()
    return score(f, val["pid"], val["cam"], grouping=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True, help="'original' and/or paths to .pt files with encoder_trainable")
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base")
    p.add_argument("--monitor-train", type=int, default=1000)
    args = p.parse_args()
    device = "cuda"

    train, val = load_cache(args.root, "train", "cache_hr"), load_cache(args.root, "val", "cache_hr")
    Ts = val["frames_per_tracklet"]
    sel = np.linspace(0, Ts - 1, T).round().astype(np.int64)
    val_rows = (np.arange(len(val["pid"]))[:, None] * Ts + sel[None]).ravel()
    val_f = np.asarray(val["frames"][val_rows]).reshape(len(val["pid"]), T, 3, 256, 128)
    mpath = Path("outputs/diag/val_masks.npy")
    if mpath.exists():
        val_m = np.load(mpath)
    else:
        print(f"Computing DeepLabV3 masks for {len(val_rows)} validation frames (first run only) ...")
        val_m = deeplab_masks(val_f.reshape(-1, 3, 256, 128), device).reshape(len(val["pid"]), T, 1, 128, 64)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        np.save(mpath, val_m)
    mon = np.sort(np.random.default_rng(1).choice(len(train["pid"]), args.monitor_train, replace=False))
    tr_rows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64)
                        for s, n in zip(train["start"][mon], train["length"][mon])])
    tr_f = np.asarray(train["frames"][tr_rows.ravel()]).reshape(len(mon), T, 3, 256, 128)
    tr_m = np.asarray(train["masks"][tr_rows.ravel()]).reshape(len(mon), T, 1, 128, 64)
    print(f"{len(val['pid'])} validation tracklets, {len(mon)} training clips for the whitening\n")

    rows = []
    for ck in args.ckpts:
        encoder = load_vjepa(args.size, device)
        if ck != "original":
            sd = torch.load(ck, map_location="cpu", weights_only=False)["encoder_trainable"]  # our own file
            missing, unexpected = encoder.load_state_dict(sd, strict=False)
            if unexpected:
                raise RuntimeError(f"{ck}: unexpected keys {unexpected[:3]}")
        r_norm = readout(encoder, val_f, val_m, tr_f, tr_m, val, False, device)
        r_cut = readout(encoder, val_f, val_m, tr_f, tr_m, val, True, device)
        print(f"{ck}\n   " + describe("normal crops ", r_norm) + "\n   " + describe("cut-outs     ", r_cut))
        rows.append((ck, r_norm, r_cut))
        del encoder
        torch.cuda.empty_cache()
    print("\nSummary (validation Rank-1 / mAP, label-free readout):")
    for ck, a, b in rows:
        print(f"  {Path(ck).parent.name + '/' + Path(ck).name if ck != 'original' else 'original V-JEPA':45s}"
              f" normal {a['rank1']:5.1f} / {a['mAP']:5.1f}   cut-out {b['rank1']:5.1f} / {b['mAP']:5.1f}")


if __name__ == "__main__":
    main()
