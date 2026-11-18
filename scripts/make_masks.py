"""
Step 1 of background swap: person masks for every iLIDS-VID frame (built once, cached).

1. Run a pretrained segmentation model (DeepLabV3-ResNet50, torchvision, trained on COCO with
   the 21 Pascal VOC categories; class 15 = person) on every frame. Frames are enlarged 4x first
   because the model was trained on much larger images than our 64x128 crops.
   Output per frame: a soft mask, 0 = background ... 255 = person, saved to data/ilids-vid/masks_cache.pt
2. Save a picture of frames, masks and masked frames to check the quality by eye.
3. Bonus test: raw-pixel re-ID with the background greyed out. If camera grouping drops a lot,
   background is the main source of the camera bias; if not, lighting on the person matters more.

Note for the report: the segmentation model was trained with labels (on COCO, not re-ID data).
The first run downloads its weights (~160 MB).

Run from the project root (jepa-reid):
    python scripts/make_masks.py
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data import load_split
from jepa_reid.data.frame_cache import even_frames, load_frame_cache, select_clips
from jepa_reid.data.gpu_augment import normalise
from jepa_reid.eval import camera_normalise, cosine_distance, evaluate
from jepa_reid.eval.shortcut import shortcut_report

PERSON = 15  # index of "person" in the VOC label set used by these weights


@torch.no_grad()
def build_masks(frames_u8, device, batch=64, scale=4):
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1).to(device).eval()
    H, W = frames_u8.shape[-2:]
    masks = torch.empty(len(frames_u8), 1, H, W, dtype=torch.uint8)
    start = time.time()
    for i in range(0, len(frames_u8), batch):
        x = frames_u8[i:i + batch].to(device).float() / 255.0
        x = F.interpolate(x, size=(H * scale, W * scale), mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(normalise(x))["out"]                    # [B, 21, 4H, 4W]
        p = logits.float().softmax(dim=1)[:, PERSON:PERSON + 1]    # probability of "person"
        p = F.interpolate(p, size=(H, W), mode="area")             # back to 128x64
        masks[i:i + batch] = (p * 255).round().to(torch.uint8).cpu()
        if (i // batch) % 100 == 0:
            print(f"  {i + len(x)}/{len(frames_u8)} frames ({time.time() - start:.0f} s)")
    return masks


def load_or_build_masks(root, frames_u8, device):
    path = Path(root) / "masks_cache.pt"
    if path.exists():
        return torch.load(path)
    print(f"Building person masks (first run only) -> {path}")
    masks = build_masks(frames_u8, device)
    torch.save(masks, path)
    return masks


def save_check_picture(frames_u8, masks, out, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(frames_u8), (n,), generator=g)
    fig, axes = plt.subplots(3, n, figsize=(n * 1.1, 3 * 2.1))
    for c, i in enumerate(idx.tolist()):
        img = frames_u8[i].permute(1, 2, 0).numpy() / 255.0
        m = masks[i, 0].numpy() / 255.0
        masked = img * m[..., None] + 0.5 * (1 - m[..., None])
        for r, (pic, cmap) in enumerate(((img, None), (m, "gray"), (masked, None))):
            axes[r, c].imshow(pic, cmap=cmap, vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    for r, name in enumerate(("frame", "person mask", "background greyed")):
        axes[r, 0].set_ylabel(name, fontsize=8)
    fig.suptitle("Person masks (DeepLabV3, COCO/VOC person class)", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


@torch.no_grad()
def pixel_fingerprints(frames, masks, cache, clips, use_mask):
    idx = even_frames(cache, clips).to(frames.device)           # [C, 16]
    x = frames[idx.flatten()].float() / 255.0
    if use_mask:
        m = masks[idx.flatten()].float() / 255.0
        x = x * m + 0.5 * (1 - m)                               # background -> plain grey
    x = F.interpolate(normalise(x), size=(32, 16), mode="area").flatten(1)
    return x.view(len(clips), 16, -1).mean(dim=1).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ilids-vid")
    p.add_argument("--split", type=int, default=0)
    args = p.parse_args()
    device = "cuda"

    cache = load_frame_cache(args.root)
    masks = load_or_build_masks(args.root, cache["frames"], device)
    print(f"Average person share of a frame: {masks.float().mean().item() / 255:.0%}")
    save_check_picture(cache["frames"], masks, Path("outputs/figures/masks_check.png"))

    # Bonus test: raw pixels with vs without background
    frames, masks_d = cache["frames"].to(device), masks.to(device)
    _, test_people = load_split(args.root, args.split)
    clips = select_clips(cache, test_people)
    pids, cams = cache["pid"][clips].numpy(), cache["cam"][clips].numpy()
    q, g = cams == 0, cams == 1
    print(f"\nRaw-pixel re-ID, split {args.split} test people:")
    print(f"  {'pixels':22s} {'fingerprints':18s} {'Rank-1':>7s} {'mAP':>7s} {'NN same cam':>12s}")
    for use_mask, name in ((False, "full frame"), (True, "background greyed")):
        raw = pixel_fingerprints(frames, masks_d, cache, clips, use_mask)
        for label, f in (("as is", raw), ("camera-normalised", camera_normalise(raw, cams))):
            cmc, mAP = evaluate(cosine_distance(f[q], f[g]), pids[q], pids[g], cams[q], cams[g])
            nn = shortcut_report(f, pids, cams)["nn_same_camera"]
            print(f"  {name:22s} {label:18s} {cmc[0]:7.1%} {mAP:7.1%} {nn:12.0%}")


if __name__ == "__main__":
    main()
