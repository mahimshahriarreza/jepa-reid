"""
Extra training data: iLIDS-VID's 300 people, as a cache in the same format as data/mars/cache_hr/train.

Why: retraining on all 625 MARS people instead of 525 gave +2.2 Rank-1, so the number of different people the
model learns from is our bottleneck. iLIDS-VID adds 300 more (airport, 2 cameras). All 300 are used: we never
test on iLIDS-VID, so nothing leaks into the MARS test.

  data/mars/cache_hr/ilids_train/frames.npy  every 2nd frame, enlarged from 128x64 to 256x128
  data/mars/cache_hr/ilids_train/masks.npy   all "person" (1 x 128 x 64, value 255): no background swap for
                                             these clips (we have no person cut-outs for them at this size)
  data/mars/cache_hr/ilids_train/meta.npz    start, length, pid, cam -- pid = 100000 + person number and
                                             cam = 11 / 12, so they can never clash with MARS ids (cams 1-6)

Size: about 2 GB. Run from the project root (jepa-reid):
    python scripts/build_ilids_extra.py
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from jepa_reid.data.ilidsvid import SEQ_DIR
from jepa_reid.data.mars import H, H_HR, W, W_HR

PID_OFFSET, CAM_OFFSET = 100000, 10


def load(path):
    img = Image.open(path).convert("RGB")
    if img.size != (W_HR, H_HR):
        img = img.resize((W_HR, H_HR), Image.BICUBIC)
    return np.asarray(img).transpose(2, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ilids-root", default="data/ilids-vid")
    p.add_argument("--out", default="data/mars/cache_hr/ilids_train")
    p.add_argument("--step", type=int, default=2, help="keep 1 of every N frames (as for MARS)")
    args = p.parse_args()
    out = Path(args.out)
    if (out / "meta.npz").exists():
        print(f"{out} already built, skipping")
        return
    seq = Path(args.ilids_root) / SEQ_DIR
    paths, starts, lengths, pids, cams = [], [], [], [], []
    for cam_i, cam in enumerate(["cam1", "cam2"], start=1):
        for person in sorted(d for d in (seq / cam).iterdir() if d.is_dir()):
            frames = sorted(person.glob("*.png"))[::args.step]
            if not frames:
                continue
            starts.append(len(paths))
            lengths.append(len(frames))
            pids.append(PID_OFFSET + int(person.name.replace("person", "")))
            cams.append(CAM_OFFSET + cam_i)
            paths += frames
    n_people = len(set(pids))
    print(f"iLIDS-VID: {n_people} people, {len(starts)} tracklets, {len(paths)} frames -> {out}")
    out.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(out / "frames.tmp.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(paths), 3, H_HR, W_HR))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i in range(0, len(paths), 2048):
            frames[i:i + 2048] = np.stack(list(ex.map(load, paths[i:i + 2048])))
    frames.flush()
    del frames
    (out / "frames.tmp.npy").replace(out / "frames.npy")
    masks = np.lib.format.open_memmap(out / "masks.npy", mode="w+", dtype=np.uint8, shape=(len(paths), 1, H, W))
    masks[:] = 255
    masks.flush()
    del masks
    np.savez(out / "meta.npz", start=np.array(starts), length=np.array(lengths), pid=np.array(pids),
             cam=np.array(cams), step=np.array(args.step))
    print(f"Done in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
