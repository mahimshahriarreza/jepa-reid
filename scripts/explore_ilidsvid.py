"""
Explore the iLIDS-VID dataset: count people, clips and frames, check image sizes,
look at the official train/test split file, and save example pictures.

Run from the project root (jepa-reid):
    python scripts/explore_ilidsvid.py
"""

import argparse
import random
import statistics
from pathlib import Path

from PIL import Image


def find_sequences(seq_root: Path):
    """Return {camera: {person: [sorted frame paths]}} for every clip on disk."""
    data = {}
    junk = []  # files that are not frames (e.g. macOS .DS_Store)
    for cam_dir in sorted(p for p in seq_root.iterdir() if p.is_dir()):
        data[cam_dir.name] = {}
        for person_dir in sorted(p for p in cam_dir.iterdir() if p.is_dir()):
            frames = sorted(person_dir.glob("*.png"))
            junk += [f for f in person_dir.iterdir() if f.is_file() and f.suffix.lower() != ".png"]
            data[cam_dir.name][person_dir.name] = frames
    return data, junk


def describe_lengths(lengths):
    return (f"min {min(lengths)}, median {statistics.median(lengths):.0f}, "
            f"mean {statistics.mean(lengths):.1f}, max {max(lengths)}")


def inspect_splits(split_dir: Path):
    print("\n=== Official train/test splits ===")
    if not split_dir.exists():
        print(f"Not found: {split_dir}")
        return
    for f in sorted(split_dir.iterdir()):
        print(f"  file: {f.name} ({f.stat().st_size} bytes)")
        if f.suffix == ".mat":
            try:
                from scipy.io import loadmat
            except ImportError:
                print("  (scipy not installed, so the .mat file can't be read yet: pip install scipy)")
                continue
            mat = loadmat(f)
            for key, value in mat.items():
                if not key.startswith("__"):
                    print(f"  variable '{key}': shape {getattr(value, 'shape', '?')}")
                    print(f"  first row (first 10 values): {value[0][:10]}")


def save_figures(data, out_dir: Path, n_people=4, n_frames=6, seed=0):
    try:
        import matplotlib
        matplotlib.use("Agg")  # save to file, no window needed
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed, so no figures were made: pip install matplotlib)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    cams = sorted(data)
    shared = sorted(set.intersection(*(set(data[c]) for c in cams)))
    rng = random.Random(seed)  # fixed seed -> same people every run
    people = rng.sample(shared, n_people)

    # Figure 1: for each person, one row per camera, frames spread evenly across the clip
    fig, axes = plt.subplots(n_people * len(cams), n_frames,
                             figsize=(n_frames * 1.3, n_people * len(cams) * 2.3))
    for i, person in enumerate(people):
        for j, cam in enumerate(cams):
            frames = data[cam][person]
            idx = [round(k * (len(frames) - 1) / (n_frames - 1)) for k in range(n_frames)]
            row = i * len(cams) + j
            for col, fi in enumerate(idx):
                ax = axes[row, col]
                ax.imshow(Image.open(frames[fi]))
                ax.set_xticks([]); ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(f"{person}\n{cam}", fontsize=7)
    fig.suptitle("iLIDS-VID: same person, two cameras (frames spread across each clip)", fontsize=9)
    fig.tight_layout()
    p1 = out_dir / "ilidsvid_examples.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)

    # Figure 2: how long the clips are, per camera
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cam in cams:
        ax.hist([len(v) for v in data[cam].values()], bins=30, alpha=0.6, label=cam)
    ax.set_xlabel("frames per clip"); ax.set_ylabel("number of clips")
    ax.set_title("iLIDS-VID clip lengths"); ax.legend()
    fig.tight_layout()
    p2 = out_dir / "ilidsvid_clip_lengths.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)

    print(f"\nSaved figures:\n  {p1}\n  {p2}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/ilids-vid", help="dataset folder")
    parser.add_argument("--out", default="outputs/figures", help="where to save figures")
    args = parser.parse_args()

    root = Path(args.root)
    data, junk = find_sequences(root / "i-LIDS-VID" / "sequences")

    print("=== Clips per camera ===")
    for cam, people in data.items():
        lengths = [len(f) for f in people.values()]
        print(f"{cam}: {len(people)} people, {sum(lengths)} frames, "
              f"clip length: {describe_lengths(lengths)}")

    cams = sorted(data)
    shared = set.intersection(*(set(data[c]) for c in cams))
    print(f"\nPeople seen by every camera: {len(shared)}")
    ids = sorted(int(p.replace("person", "")) for p in shared)
    missing = sorted(set(range(ids[0], ids[-1] + 1)) - set(ids))
    print(f"ID numbers run from {ids[0]} to {ids[-1]}; {len(missing)} numbers unused "
          f"(first few: {missing[:10]})")

    empty = [(c, p) for c in cams for p, f in data[c].items() if len(f) == 0]
    print(f"Empty clips: {len(empty)}")
    print(f"Non-image files found (ignored): {len(junk)}"
          + (f", e.g. {junk[0].name}" if junk else ""))

    # Image sizes: check the first frame of every clip
    sizes = {}
    for cam in cams:
        for frames in data[cam].values():
            if frames:
                s = Image.open(frames[0]).size  # (width, height)
                sizes[s] = sizes.get(s, 0) + 1
    print("\n=== Image sizes (width x height: number of clips) ===")
    for (w, h), n in sorted(sizes.items(), key=lambda x: -x[1]):
        print(f"  {w} x {h}: {n}")

    inspect_splits(root / "train-test people splits")
    save_figures(data, Path(args.out))


if __name__ == "__main__":
    main()
