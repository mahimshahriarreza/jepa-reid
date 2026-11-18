"""
Build the MARS caches (run once): frames shrunk to 128x64, stored as memory-mapped .npy files.

  data/mars/cache/split.json   100 training people held out for validation (fixed seed)
  data/mars/cache/train/       every 2nd frame of every training tracklet + person masks
  data/mars/cache/val/         16 evenly spaced frames per tracklet of the validation people
  data/mars/cache/test/        16 evenly spaced frames per test tracklet (junk removed)

Disk: about 6.3 + 2.1 (masks) + 0.5 + 4.5 GB. Time: roughly 5-20 minutes, mostly the masks.
Safe to re-run: finished parts are skipped.

Run from the project root (jepa-reid):
    python scripts/build_mars_cache.py
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from jepa_reid.data.mars import H, JUNK, T_EVAL, W, even_indices, image_path, load_info, make_split


def load_resized(path):
    img = Image.open(path).convert("RGB").resize((W, H), Image.BOX)  # BOX = average pixels when shrinking
    return np.asarray(img).transpose(2, 0, 1)                         # [3, H, W]


def write_frames(paths, out_file, workers=8, chunk=4096):
    arr = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.uint8, shape=(len(paths), 3, H, W))
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(paths), chunk):
            arr[i:i + chunk] = np.stack(list(ex.map(load_resized, paths[i:i + chunk])))
            if (i // chunk) % 10 == 0:
                print(f"    {min(i + chunk, len(paths))}/{len(paths)} frames ({time.time() - start:.0f} s)")
    arr.flush()
    del arr


def build(root, name, paths, meta, force=False):
    d = root / "cache" / name
    if (d / "meta.npz").exists() and not force:
        print(f"[{name}] already built, skipping")
        return
    d.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] {len(paths)} frames -> {d}")
    write_frames(paths, d / "frames.npy")
    np.savez(d / "meta.npz", **meta)  # written last: its presence means "finished"


def build_masks(root, device, batch=64):
    d = root / "cache" / "train"
    if (d / "masks.npy").exists():
        print("[train masks] already built, skipping")
        return
    import torch

    from jepa_reid.data.person_masks import load_segmenter, person_masks

    frames = np.load(d / "frames.npy", mmap_mode="r")
    tmp = d / "masks_tmp.npy"
    masks = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(frames), 1, H, W))
    model = load_segmenter(device)
    start = time.time()
    print(f"[train masks] {len(frames)} frames (downloads the segmentation model on first use)")
    for i in range(0, len(frames), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(device)
        masks[i:i + batch] = person_masks(model, x).cpu().numpy()
        if (i // batch) % 400 == 0:
            print(f"    {min(i + batch, len(frames))}/{len(frames)} ({time.time() - start:.0f} s)")
    masks.flush()
    del masks
    tmp.rename(d / "masks.npy")  # renamed only when complete


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    p.add_argument("--train-step", type=int, default=2, help="keep 1 of every N training frames")
    p.add_argument("--n-val", type=int, default=100, help="training people held out for validation")
    p.add_argument("--no-masks", action="store_true")
    args = p.parse_args()
    root = Path(args.root)
    names, tracks, query_idx = load_info(root)

    # Validation split (fixed seed, saved so every run uses the same people)
    split_file = root / "cache" / "split.json"
    split_file.parent.mkdir(parents=True, exist_ok=True)
    if not split_file.exists():
        split_file.write_text(json.dumps(make_split(tracks["train"][:, 2], args.n_val), indent=1))
    split = json.loads(split_file.read_text())
    print(f"Split: {len(split['train_pids'])} training people, {len(split['val_pids'])} validation people")

    # train: every Nth frame of every training tracklet
    tr = tracks["train"]
    paths, starts, lengths = [], [], []
    for s, e, _, _ in tr:
        rows = list(range(s, e + 1, args.train_step))
        starts.append(len(paths))
        lengths.append(len(rows))
        paths += [image_path(root, "train", names["train"][k]) for k in rows]
    build(root, "train", paths, dict(start=np.array(starts), length=np.array(lengths),
                                     pid=tr[:, 2], cam=tr[:, 3], step=np.array(args.train_step)))

    # val: 16 even frames per tracklet of the validation people
    vrows = tr[np.isin(tr[:, 2], split["val_pids"])]
    paths = [image_path(root, "train", names["train"][k]) for s, e, _, _ in vrows for k in even_indices(s, e)]
    build(root, "val", paths, dict(pid=vrows[:, 2], cam=vrows[:, 3]))

    # test: 16 even frames per test tracklet, junk removed
    te = tracks["test"]
    is_query = np.zeros(len(te), dtype=bool)
    is_query[query_idx] = True
    keep = te[:, 2] != JUNK
    paths = [image_path(root, "test", names["test"][k]) for s, e, _, _ in te[keep] for k in even_indices(s, e)]
    build(root, "test", paths, dict(pid=te[keep, 2], cam=te[keep, 3], is_query=is_query[keep]))
    print(f"  test: {is_query[keep].sum()} queries, {(~is_query[keep]).sum()} gallery tracklets "
          f"(official: 1980 / 9330), {T_EVAL} frames each")

    if not args.no_masks:
        build_masks(root, "cuda")
    print("Done.")


if __name__ == "__main__":
    main()
