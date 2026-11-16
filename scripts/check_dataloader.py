"""
Sanity-check the iLIDS-VID data loader before we build any model on top of it.

Run from the project root (jepa-reid):
    python scripts/check_dataloader.py
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from jepa_reid.data import ClipDataset, build_clips, load_split
from jepa_reid.data.ilidsvid import MEAN, STD


def save_clip_picture(clip, path):
    """Undo the normalisation and save the 16 frames side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    frames = (clip * std + mean).clamp(0, 1).permute(0, 2, 3, 1).numpy()  # [T, H, W, 3]

    fig, axes = plt.subplots(1, len(frames), figsize=(len(frames) * 0.8, 2))
    for ax, f in zip(axes, frames):
        ax.imshow(f); ax.axis("off")
    fig.suptitle("One training window (16 consecutive frames)", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/ilids-vid")
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    # 1. Split
    train_people, test_people = load_split(args.root, args.split)
    print(f"Split {args.split}: {len(train_people)} training people, {len(test_people)} test people")
    print(f"  first training people: {train_people[:5]}")
    print(f"  overlap between train and test: {len(set(train_people) & set(test_people))} (must be 0)")

    # 2. Clips
    train_clips = build_clips(args.root, train_people, relabel=True)
    test_clips = build_clips(args.root, test_people)
    print(f"Training clips: {len(train_clips)}, test clips: {len(test_clips)}")
    labels = sorted({c[1] for c in train_clips})
    print(f"  training labels run {labels[0]}..{labels[-1]} ({len(labels)} people)")

    # 3. Dataset + DataLoader
    train_set = ClipDataset(train_clips, num_frames=16, train=True)
    loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=args.workers)

    start = time.time()
    x, y, cam = next(iter(loader))
    print(f"\nOne batch loaded in {time.time() - start:.2f} s")
    print(f"  clips tensor: {tuple(x.shape)}  (batch, frames, colours, height, width)")
    print(f"  labels: {y.tolist()}")
    print(f"  cameras: {cam.tolist()}")
    print(f"  pixel values after normalisation: mean {x.mean():.2f}, std {x.std():.2f} (roughly 0 and 1 is good)")

    # Time a full pass over the training set
    start = time.time()
    for _ in loader:
        pass
    print(f"Full pass over {len(train_set)} training clips: {time.time() - start:.1f} s")

    # 4. Test-mode check: same clip twice must give identical frames
    test_set = ClipDataset(test_clips, num_frames=16, train=False)
    a, _, _ = test_set[0]
    b, _, _ = test_set[0]
    print(f"Test mode repeatable: {torch.equal(a, b)} (must be True)")

    out = Path("outputs/figures/dataloader_example.png")
    save_clip_picture(x[0], out)
    print(f"Saved {out}")


if __name__ == "__main__":  # required on Windows when using num_workers > 0
    main()
