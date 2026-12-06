"""
Turn MEVID's training tracklets into person cut-outs, in the same cache format as our web cut-outs
(data/mars/cache_hr/web_*), so Temporal LeJEPA can pretrain on them with --web web_cutouts,web_mevid.

MEVID (Davila et al., WACV 2023; CC BY 4.0) is surveillance video from 33 fixed cameras at one facility, indoors and
outdoors. It already comes as person tracklets, in MARS's own layout:
    data/mevid/train_name.txt          one image name per line, e.g. 0201O003C330T004F00192.jpg
    data/mevid/track_train_info.txt    one tracklet per line: start_index end_index person outfit camera
    data/mevid/bbox_train/...          the images
So no detection or tracking is needed, only the cut-out step of build_web_cutouts.py:

  * every 2nd frame (as for MARS), up to 2 pieces of 48 sampled frames per tracklet, spread over it
    (MEVID tracklets are ~590 frames long; a few pieces per tracklet keeps the disk use reasonable and gives every
    tracklet a similar weight)
  * frames resized to 256 x 128 (as MARS's own crops are)
  * tracklets whose people are tiny in the original video are skipped (--min-height)
  * DeepLabV3 person mask, keeping only the target person (neighbours removed), pieces with bad masks dropped,
    and a sharpness score per piece (training skips the blurriest with --min-sharp), all exactly as before
  * the person / outfit labels are NOT used for anything: this is unlabelled pretraining data

Run from the project root (jepa-reid):
    python scripts/build_mevid_cutouts.py --max-tracklets 50       # quick test (a minute or two)
    python scripts/build_mevid_cutouts.py                          # everything (roughly 40-80 minutes)
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_web_cutouts import CacheWriter, save_examples  # noqa: E402  (same mask / filter / writer code)
from jepa_reid.data.mars import H_HR, W_HR  # noqa: E402


def find_image(root, name, cache={}):
    """MEVID stores chips in sub-folders of bbox_train; find which layout this copy uses (checked once)."""
    pid = name[:4]
    if "layout" not in cache:
        for cand in (root / "bbox_train" / pid / name, root / "bbox_train" / name):
            if cand.exists():
                cache["layout"] = "pid" if cand.parent.name == pid else "flat"
                break
        else:
            hits = list((root / "bbox_train").rglob(name))
            if not hits:
                raise FileNotFoundError(f"cannot find {name} under {root / 'bbox_train'}")
            rel = hits[0].relative_to(root / "bbox_train")
            cache["layout"] = "pid" if len(rel.parts) == 2 and rel.parts[0] == pid else "scan"
            if cache["layout"] == "scan":
                print("unusual folder layout: indexing all images once (a few minutes)...")
                cache["index"] = {p.name: p for p in (root / "bbox_train").rglob("*.jpg")}
    if cache["layout"] == "pid":
        return root / "bbox_train" / pid / name
    if cache["layout"] == "flat":
        return root / "bbox_train" / name
    return cache["index"][name]


def load(path):
    img = cv2.imread(str(path))
    if img is None:
        return None, 0
    h = img.shape[0]
    img = cv2.resize(img, (W_HR, H_HR), interpolation=cv2.INTER_AREA if h >= H_HR else cv2.INTER_LINEAR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mevid")
    p.add_argument("--out", default="data/mars/cache_hr/web_mevid")
    p.add_argument("--step", type=int, default=2, help="use 1 of every N frames (2, as for MARS)")
    p.add_argument("--piece", type=int, default=48, help="frames per piece (after --step)")
    p.add_argument("--min-len", type=int, default=12, help="skip tracklets shorter than this (after --step); "
                                                          "our model trains on 8-frame clips")
    p.add_argument("--min-height", type=int, default=80, help="skip tracklets whose chips are smaller than this (pixels)")
    p.add_argument("--pieces", type=int, default=2, help="pieces per tracklet, spread over it (long tracklets only)")
    p.add_argument("--max-tracklets", type=int, default=0, help="only the first N tracklets (quick test)")
    p.add_argument("--workers", type=int, default=8, help="threads reading JPEGs")
    args = p.parse_args()

    root, out = Path(args.root), Path(args.out)
    if (out / "meta.npz").exists():
        raise SystemExit(f"{out} already built; delete the folder to rebuild")
    names = (root / "train_name.txt").read_text().split()
    # the file stores whole numbers in scientific notation (0.000000000000000000e+00), so read as float and round
    tracks = np.rint(np.loadtxt(root / "track_train_info.txt", dtype=np.float64, ndmin=2)).astype(np.int64)
    if tracks.shape[1] < 5:
        raise SystemExit(f"track_train_info.txt has {tracks.shape[1]} columns, expected 5")
    s0, e0, p0, o0, c0 = tracks[0, :5]
    print(f"first tracklet: images {s0}-{e0} ({names[s0]} ... {names[e0]}), person {p0}, outfit {o0}, camera {c0}")
    if args.max_tracklets:
        tracks = tracks[:args.max_tracklets]
    print(f"MEVID train: {len(names):,} images, {len(tracks):,} tracklets, "
          f"{len(np.unique(tracks[:, 2]))} people, {len(np.unique(tracks[:, 4]))} cameras -> {out}")

    find_image(root, names[int(tracks[0, 0])])                                       # settle the folder layout once
    device = "cuda" if torch.cuda.is_available() else "cpu"
    writer = CacheWriter(out, device)
    pool = ThreadPoolExecutor(args.workers)
    t0 = time.time()
    skipped = {"short": 0, "small": 0, "unreadable": 0}
    used = 0
    for k, (s, e, pid, outfit, cam) in enumerate(tracks[:, :5]):
        idx = np.arange(s, e + 1)[::args.step]
        if len(idx) < args.min_len:
            skipped["short"] += 1
            continue
        L = len(idx)
        n_pieces = max(1, min(args.pieces, L // args.piece))                       # only long tracklets give 2
        kept_any = False
        for j in range(n_pieces):
            c = int((j + 0.5) * L / n_pieces)                                      # pieces spread over the tracklet
            sel = idx[max(0, c - args.piece // 2):][:args.piece]
            res = list(pool.map(lambda i: load(find_image(root, names[i])), sel))
            crops = [im for im, _ in res if im is not None]
            if len(crops) < args.min_len:
                skipped["unreadable"] += 1
                continue
            if np.median([h for im, h in res if im is not None]) < args.min_height:
                skipped["small"] += 1
                break                                                              # same person size all along
            writer.cam_now = int(cam)
            writer.add(crops, k)                                                    # k: tracklet number, not a label
            kept_any = True
        used += kept_any
        if (k + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{len(tracks)} tracklets ({used} kept), {writer.n:,} crops written, "
                  f"{el / 60:.1f} min, about {el / (k + 1) * (len(tracks) - k - 1) / 60:.0f} min left", flush=True)
    writer.close(args.step, ["mevid"])
    pool.shutdown()

    meta = np.load(out / "meta.npz")
    n = len(meta["start"])
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min: {n:,} pieces, {int(meta['length'].sum()):,} crops; "
          f"skipped {skipped['short']} short, {skipped['small']} small, {skipped['unreadable']} unreadable tracklets, "
          f"{writer.dropped} pieces dropped for bad masks.")
    if n:
        pc = np.percentile(meta["sharp"], [5, 10, 25, 50, 75])
        print("Sharpness (variance of Laplacian) at 5/10/25/50/75%: " + " / ".join(f"{v:.0f}" for v in pc))
        size = sum(f.stat().st_size for f in out.glob("*.npy")) / 1e9
        print(f"Disk: {size:.1f} GB")
        save_examples(out)
        print(f"Check pictures: {out / 'examples' / 'check_cutouts.png'}")


if __name__ == "__main__":
    main()
