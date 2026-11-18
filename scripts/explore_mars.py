"""
Explore MARS: tracklets, people, cameras, clip lengths, image sizes, special ids,
download integrity, and how much memory a frame cache would need.

Expected layout (data/mars):
  bbox_train/<pid>/<pid>C<cam>T<tracklet>F<frame>.jpg
  bbox_test/<pid>/...
  info/train_name.txt, test_name.txt, tracks_train_info.mat, tracks_test_info.mat, query_IDX.mat

tracks_*_info rows: [first frame index, last frame index, person id, camera] (1-based indices
into the *_name.txt list). query_IDX: 1-based rows of tracks_test_info used as queries.

Run from the project root (jepa-reid):
    python scripts/explore_mars.py
"""

import argparse
import os
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat


def load_info(root):
    info = root / "info"
    names = {s: [l.strip() for l in open(info / f"{s}_name.txt") if l.strip()] for s in ("train", "test")}
    tracks = {
        "train": loadmat(info / "tracks_train_info.mat")["track_train_info"].astype(int),
        "test": loadmat(info / "tracks_test_info.mat")["track_test_info"].astype(int),
    }
    query_idx = loadmat(info / "query_IDX.mat")["query_IDX"].astype(int).flatten() - 1  # to 0-based
    return names, tracks, query_idx


def path_of(root, split, name):
    return root / f"bbox_{split}" / name[:4] / name


def describe(label, tr):
    lengths = tr[:, 1] - tr[:, 0] + 1
    pids, cams = tr[:, 2], tr[:, 3]
    real = pids > 0
    print(f"\n{label}: {len(tr)} tracklets, {len(np.unique(pids[real]))} people (id > 0), "
          f"{lengths.sum()} frames")
    print(f"  tracklet length: min {lengths.min()}, median {int(np.median(lengths))}, "
          f"mean {lengths.mean():.1f}, max {lengths.max()}")
    print(f"  tracklets per camera: {dict(sorted(Counter(cams.tolist()).items()))}")
    special = Counter(p for p in pids.tolist() if p <= 0)
    if special:
        print(f"  special person ids (not real people): {dict(special)}  "
              f"(0 = distractor: kept in gallery, never a correct match; -1 = junk: removed from evaluation)")
    real_cams = Counter(len(np.unique(cams[pids == p])) for p in np.unique(pids[real]))
    print(f"  cameras per person: {dict(sorted(real_cams.items()))}")
    return lengths


def integrity(root, names, split):
    """Every file listed in *_name.txt must exist on disk."""
    on_disk = set()
    for d in os.scandir(root / f"bbox_{split}"):
        if d.is_dir():
            on_disk.update(f.name for f in os.scandir(d.path) if f.name.endswith(".jpg"))
    listed = set(names[split])
    missing = listed - on_disk
    extra = on_disk - listed
    print(f"  {split}: {len(listed)} files listed, {len(on_disk)} on disk, "
          f"{len(missing)} missing, {len(extra)} extra" + (f" (e.g. missing {sorted(missing)[:3]})" if missing else ""))
    return len(missing) == 0


def save_figures(root, names, tracks, out, n_people=4, n_frames=6, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = tracks["train"]
    rng = random.Random(seed)
    # people with tracklets in at least 2 cameras
    pids = [p for p in np.unique(tr[:, 2]) if len(np.unique(tr[tr[:, 2] == p, 3])) >= 2]
    chosen = rng.sample(pids, n_people)

    fig, axes = plt.subplots(n_people * 2, n_frames, figsize=(n_frames * 1.2, n_people * 2 * 2.3))
    for i, p in enumerate(chosen):
        rows = tr[tr[:, 2] == p]
        cams = np.unique(rows[:, 3])[:2]
        for j, cam in enumerate(cams):
            s, e, _, _ = rows[rows[:, 3] == cam][0]
            idx = np.linspace(s - 1, e - 1, n_frames).round().astype(int)
            for c, k in enumerate(idx):
                ax = axes[i * 2 + j, c]
                ax.imshow(Image.open(path_of(root, "train", names["train"][k])))
                ax.set_xticks([]); ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(f"person {p}\ncam {cam}", fontsize=7)
    fig.suptitle("MARS: same person, two cameras (frames spread across one tracklet)", fontsize=9)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "mars_examples.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for split, colour in (("train", "#2a78d6"), ("test", "#eb6834")):
        t = tracks[split]
        ax.hist(np.clip(t[:, 1] - t[:, 0] + 1, 0, 300), bins=60, alpha=0.6, color=colour, label=split)
    ax.set_xlabel("frames per tracklet (clipped at 300)")
    ax.set_ylabel("number of tracklets")
    ax.set_title("MARS tracklet lengths")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "mars_tracklet_lengths.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved {out / 'mars_examples.png'} and {out / 'mars_tracklet_lengths.png'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    p.add_argument("--out", default="outputs/figures")
    p.add_argument("--skip-integrity", action="store_true", help="skip the (slow-ish) file check")
    args = p.parse_args()
    root = Path(args.root)

    names, tracks, query_idx = load_info(root)
    print(f"Names listed: train {len(names['train'])}, test {len(names['test'])}")
    train_len = describe("TRAIN", tracks["train"])
    test_len = describe("TEST (query + gallery)", tracks["test"])

    q_mask = np.zeros(len(tracks["test"]), dtype=bool)
    q_mask[query_idx] = True
    describe("  QUERY", tracks["test"][q_mask])
    describe("  GALLERY (test tracklets not used as queries)", tracks["test"][~q_mask])

    # Image size from a random sample
    rng = random.Random(0)
    sizes = Counter(Image.open(path_of(root, "train", n)).size for n in rng.sample(names["train"], 200))
    print(f"\nImage sizes (width x height) in a sample of 200: {dict(sizes)}")

    # Memory needed to cache frames at 128x64 (our model's input size), uint8
    per_frame = 128 * 64 * 3
    total = int(train_len.sum() + test_len.sum())
    print(f"\nFrame cache at 128x64 (uint8), all {total} frames:")
    for k in (1, 2, 4, 8):
        print(f"  keep 1 of every {k} frames: {total // k * per_frame / 1e9:5.1f} GB")
    # Shortest tracklets limit how many frames a window can use
    for k in (1, 2, 4):
        for T in (8, 16):
            print(f"  keep 1 of every {k}, need {T} frames -> tracklet must be >= {k * T} frames: "
                  f"train {np.mean(train_len >= k * T):.0%}, test {np.mean(test_len >= k * T):.0%} qualify")

    if not args.skip_integrity:
        print("\nDownload integrity:")
        ok = integrity(root, names, "train") & integrity(root, names, "test")
        print(f"  {'COMPLETE' if ok else 'SOME FILES MISSING'}")

    save_figures(root, names, tracks, Path(args.out))


if __name__ == "__main__":
    main()
