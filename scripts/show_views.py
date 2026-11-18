"""
Look at what the model will be trained on: the 6 views of a few frames,
for given augmentation settings. Always check augmentations by eye before training.

Run from the project root (jepa-reid):
    python scripts/show_views.py                                   # baseline settings
    python scripts/show_views.py --channel-gain 0.2 --grey-p 0.4   # EXP-A settings
    python scripts/show_views.py --channel-gain 0.2 --grey-p 0.4 --local-scale 0.25 0.5 --centre 0.5
    python scripts/show_views.py --mars --frames 8 --channel-gain 0.2 --grey-p 0.4 --local-scale 0.25 0.5 --centre 0.5 --bg-swap-p 0.8
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from jepa_reid.data.frame_cache import load_frame_cache
from jepa_reid.data.gpu_augment import make_views
from jepa_reid.data.ilidsvid import MEAN, STD


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/ilids-vid")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--grey-p", type=float, default=0.2)
    p.add_argument("--channel-gain", type=float, default=0.0)
    p.add_argument("--local-scale", type=float, nargs=2, default=[0.1, 0.4])
    p.add_argument("--centre", type=float, default=1.0)
    p.add_argument("--bg-swap-p", type=float, default=0.0)
    p.add_argument("--mars", action="store_true", help="use the MARS training cache instead of iLIDS-VID")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    masks = None
    if args.mars:
        import numpy as np
        from jepa_reid.data.mars import load_cache
        cache = load_cache("data/mars" if args.root == "data/ilids-vid" else args.root, "train")
        idx = np.sort(np.random.default_rng(args.seed).choice(len(cache["frames"]), args.frames, replace=False))
        batch = torch.from_numpy(cache["frames"][idx]).to(device)
        if args.bg_swap_p > 0:
            masks = torch.from_numpy(cache["masks"][idx]).to(device)
    else:
        cache = load_frame_cache(args.root)
        idx = torch.randint(0, len(cache["frames"]), (args.frames,))
        batch = cache["frames"][idx].to(device)
        if args.bg_swap_p > 0:
            masks = torch.load(Path(args.root) / "masks_cache.pt")[idx].to(device)
    views = make_views(batch, grey_p=args.grey_p, channel_gain=args.channel_gain,
                       local_scale=tuple(args.local_scale), centre=args.centre,
                       masks_u8=masks, bg_swap_p=args.bg_swap_p)  # [6, B, 3, H, W]

    mean = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 1, 3, 1, 1)
    views = (views * std + mean).clamp(0, 1).permute(1, 0, 3, 4, 2).cpu().numpy()  # [B, 6, H, W, 3]
    originals = batch.permute(0, 2, 3, 1).cpu().numpy()

    titles = ["original", "global 1", "global 2", "local 1", "local 2", "local 3", "local 4"]
    fig, axes = plt.subplots(args.frames, 7, figsize=(7 * 1.1, args.frames * 2.1))
    for r in range(args.frames):
        imgs = [originals[r]] + list(views[r])
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=7)
    fig.suptitle(f"Views: channel gain ±{args.channel_gain}, greyscale p={args.grey_p}, "
                 f"local crops {args.local_scale[0]}-{args.local_scale[1]}, centre {args.centre}, "
                 f"bg swap {args.bg_swap_p}", fontsize=9)
    fig.tight_layout()
    out = Path("outputs/figures") / (("mars_" if args.mars else "") + f"views_gain{args.channel_gain}_grey{args.grey_p}"
                                     f"_local{args.local_scale[0]}-{args.local_scale[1]}_centre{args.centre}"
                                     f"_bg{args.bg_swap_p}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
