"""
Build the FULL-RESOLUTION MARS cache (run once): frames at MARS's native 256x128, memory-mapped .npy.

Why: the original cache shrank frames to 128x64 and V-JEPA then stretched them back to 256x128, so the
model never saw 3/4 of the pixels (clothing texture, logos, bag straps). Published video re-ID methods
train at 256x128.

  data/mars/cache_hr/train/  every 2nd frame of every training tracklet, the SAME rows as cache/train
                             (so the existing person masks in cache/train/masks.npy line up and are reused)
  data/mars/cache_hr/val/    32 evenly spaced frames per tracklet of the validation people
  data/mars/cache_hr/test/   32 evenly spaced frames per test tracklet (junk removed)
                             32 = two interleaved 16-frame clips, so a tracklet can be scored with 1 or 2 clips

Disk: about 25 + 4 + 36 GB = 65 GB. Time: roughly 20-40 minutes (reading ~650k JPEGs).
Safe to re-run: finished parts are skipped (meta.npz is written last).

Run from the project root (jepa-reid):
    python scripts/build_mars_cache_hr.py
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from jepa_reid.data.mars import H_HR, JUNK, T_EVAL_HR, W_HR, even_indices, image_path, load_info, load_split

CACHE = "cache_hr"


def load_full(path):
    img = Image.open(path).convert("RGB")
    if img.size != (W_HR, H_HR):                       # MARS crops are 256x128 already; resize only if not
        img = img.resize((W_HR, H_HR), Image.BICUBIC)
    return np.asarray(img).transpose(2, 0, 1)          # [3, 256, 128]


def write_frames(paths, out_file, workers=12, chunk=2048):
    tmp = out_file.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(paths), 3, H_HR, W_HR))
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(paths), chunk):
            arr[i:i + chunk] = np.stack(list(ex.map(load_full, paths[i:i + chunk])))
            if (i // chunk) % 20 == 0:
                done = min(i + chunk, len(paths))
                rate = done / max(time.time() - start, 1e-6)
                print(f"    {done}/{len(paths)} frames ({time.time() - start:.0f} s, about "
                      f"{(len(paths) - done) / rate / 60:.0f} min left)")
    arr.flush()
    del arr
    tmp.replace(out_file)


def build(root, name, paths, meta):
    d = root / CACHE / name
    if (d / "meta.npz").exists():
        print(f"[{name}] already built, skipping")
        return
    d.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] {len(paths)} frames ({len(paths) * 3 * H_HR * W_HR / 1e9:.1f} GB) -> {d}")
    write_frames(paths, d / "frames.npy")
    np.savez(d / "meta.npz", **meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    args = p.parse_args()
    root = Path(args.root)
    names, tracks, query_idx = load_info(root)
    split = load_split(root)                           # the same validation people as every earlier run

    # train: same rows as the original cache (so its masks line up)
    old = np.load(root / "cache" / "train" / "meta.npz")
    step = int(old["step"])
    tr = tracks["train"]
    paths, starts, lengths = [], [], []
    for s, e, _, _ in tr:
        rows = list(range(s, e + 1, step))
        starts.append(len(paths))
        lengths.append(len(rows))
        paths += [image_path(root, "train", names["train"][k]) for k in rows]
    if not (np.array_equal(starts, old["start"]) and np.array_equal(lengths, old["length"])):
        raise RuntimeError("training rows don't match cache/train -- the masks would not line up")
    build(root, "train", paths, dict(start=np.array(starts), length=np.array(lengths), pid=tr[:, 2], cam=tr[:, 3],
                                     step=np.array(step)))

    # val: 32 even frames per tracklet of the validation people
    vrows = tr[np.isin(tr[:, 2], split["val_pids"])]
    paths = [image_path(root, "train", names["train"][k])
             for s, e, _, _ in vrows for k in even_indices(s, e, T_EVAL_HR)]
    build(root, "val", paths, dict(pid=vrows[:, 2], cam=vrows[:, 3]))

    # test: 32 even frames per test tracklet, junk removed
    te = tracks["test"]
    is_query = np.zeros(len(te), dtype=bool)
    is_query[query_idx] = True
    keep = te[:, 2] != JUNK
    paths = [image_path(root, "test", names["test"][k])
             for s, e, _, _ in te[keep] for k in even_indices(s, e, T_EVAL_HR)]
    build(root, "test", paths, dict(pid=te[keep, 2], cam=te[keep, 3], is_query=is_query[keep]))
    print(f"  test: {is_query[keep].sum()} queries, {(~is_query[keep]).sum()} gallery tracklets, "
          f"{T_EVAL_HR} frames each")
    print("Done.")


if __name__ == "__main__":
    main()
