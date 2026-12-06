"""
Unlabelled person tracklets from web videos and MOT17/MOT20, for label-free pretraining.

What it does, for every video (data/web/videos/*) and every MOT sequence (data/web/mot/MOT17|MOT20/...):
  1. Detect people (COCO Faster R-CNN) on every 2nd frame, the same spacing as our MARS cache.
  2. Throw away boxes that are too small, cut off by the frame edge, oddly shaped, or overlapping another
     person (a crop with two people in it would teach the wrong thing).
  3. Link boxes over time into tracklets with a simple box-overlap tracker. Keep tracklets of at least
     16 kept frames (V-JEPA reads 16); split long ones into pieces of at most 96.
  4. Crop each person at 256 x 128 (MARS shape) and compute a person mask with DeepLabV3. The mask is what
     turns a crop into a cut-out: at training time everything outside it becomes one flat neutral colour.
     Only the tracked person is kept in the mask (DeepLabV3 also marks neighbours at the side), and tracklets
     whose mask is mostly empty (false detections, people mostly hidden) are dropped.
  5. Write everything in our usual cache format, so the training scripts read it like MARS:
        <out>/frames.npy  uint8 [N, 3, 256, 128]  full crops (the mask is applied at training time)
        <out>/masks.npy   uint8 [N, 1, 128, 64]   person masks, 0 = background ... 255 = person
        <out>/meta.npz    start, length, pid, cam, step, sources
        (meta also has "sharp": a blur score per piece, so blurry pieces can be skipped at training time)
     plus <out>/examples/: check pictures (cut-outs, and a blur ladder) and a few transparent PNG cut-outs.

No human labels are used anywhere. MOT's gt/ and det/ folders (human boxes and identities) are ignored:
we run our own detector and tracker. "pid" here is only a running tracklet number (pieces of one long
track share it) and "cam" is the source number -- NOT person labels: never use this cache with
--extra-train in the supervised script.

MOT17 stores each sequence three times (-DPM, -FRCNN, -SDP: same images, different public detections),
so each sequence is used once.

Run from the project root (jepa-reid). Quick test on 3 sources first:
    python scripts/build_web_cutouts.py --max-sources 3 --out data/mars/cache_hr/web_test
Then everything:
    python scripts/build_web_cutouts.py
"""

import argparse
import configparser
import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data.gpu_augment import normalise
from jepa_reid.data.mars import H, H_HR, W, W_HR
from jepa_reid.demo.tracking import iou_matrix

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
HEADER_BYTES = 128          # fixed .npy header size, so the row count can be filled in at the end
PERSON_VOC = 15             # "person" in DeepLabV3's label set


# ----------------------------------------------------------------------------- sources
def find_sources(videos_dir, mot_dir):
    """List of (name, kind, path, fps). kind = "video" or "images"."""
    out = []
    vd = Path(videos_dir)
    if vd.exists():
        for f in sorted(vd.iterdir()):
            if f.suffix.lower() in VIDEO_EXT:
                cap = cv2.VideoCapture(str(f))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                cap.release()
                out.append((f"video/{f.name}", "video", f, fps))
    md = Path(mot_dir)
    seen = set()
    if md.exists():
        for seqinfo in sorted(md.rglob("seqinfo.ini")):
            seq = seqinfo.parent
            key = "-".join(seq.name.split("-")[:2])          # MOT17-02-FRCNN -> MOT17-02
            if key in seen:
                continue
            seen.add(key)
            cfg = configparser.ConfigParser()
            cfg.read(seqinfo)
            fps = float(cfg["Sequence"].get("frameRate", 25))
            img_dir = seq / cfg["Sequence"].get("imDir", "img1")
            out.append((f"mot/{key}", "images", img_dir, fps))
    return out


def read_frames(kind, path, step):
    """Yield every step-th frame as RGB uint8 [H, W, 3]."""
    if kind == "video":
        cap = cv2.VideoCapture(str(path))
        i = 0
        while True:
            if i % step == 0:
                ok, fr = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            elif not cap.grab():
                break
            i += 1
        cap.release()
    else:
        for f in sorted(Path(path).glob("*.jpg"))[::step]:
            fr = cv2.imread(str(f))
            if fr is not None:
                yield cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- crops and filters
def crop_person(frame, box, pad=0.05):
    """Same as the demo's crop: widen the box to 2:1 (height:width), crop, resize to 256 x 128."""
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = (y2 - y1) * (1 + pad), (x2 - x1) * (1 + pad)
    if h < 2 * w:
        h = 2 * w
    else:
        w = h / 2
    X1, Y1 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X2, Y2 = int(round(cx + w / 2)), int(round(cy + h / 2))
    Hf, Wf = frame.shape[:2]
    out = np.zeros((max(1, Y2 - Y1), max(1, X2 - X1), 3), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = max(0, X1), max(0, Y1), min(Wf, X2), min(Hf, Y2)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - Y1:sy2 - Y1, sx1 - X1:sx2 - X1] = frame[sy1:sy2, sx1:sx2]
    return cv2.resize(out, (W_HR, H_HR), interpolation=cv2.INTER_AREA)


def clean_boxes(boxes, frame_shape, min_height, margin=4, overlap=0.25):
    """Keep boxes that are tall enough, person-shaped, inside the frame, and not overlapping another person."""
    if len(boxes) == 0:
        return boxes
    Hf, Wf = frame_shape[:2]
    b = np.asarray(boxes, float)
    h, w = b[:, 3] - b[:, 1], b[:, 2] - b[:, 0]
    ok = (h >= min_height) & (h / np.maximum(w, 1) >= 1.2) & (h / np.maximum(w, 1) <= 5.0)
    ok &= (b[:, 0] > margin) & (b[:, 1] > margin) & (b[:, 2] < Wf - margin) & (b[:, 3] < Hf - margin)
    # overlap with any other detected person: intersection / smaller box area
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    area = h * w
    frac = (ix * iy) / np.maximum(np.minimum(area[:, None], area[None, :]), 1)
    np.fill_diagonal(frac, 0)
    ok &= frac.max(axis=1) <= overlap
    return b[ok]


# ----------------------------------------------------------------------------- tracker
class Tracker:
    """Greedy box-overlap tracker that keeps 256 x 128 crops and hands finished pieces to a callback."""

    def __init__(self, emit, iou_thr=0.3, max_age=3, min_len=16, max_len=96):
        self.emit, self.iou_thr, self.max_age = emit, iou_thr, max_age
        self.min_len, self.max_len = min_len, max_len
        self.tracks, self.next_pid = [], 0

    def _finish(self, t):
        if len(t["crops"]) >= self.min_len:
            self.emit(t["crops"], t["pid"])
        t["crops"] = []

    def update(self, boxes, frame, step):
        live = [t for t in self.tracks if step - t["last"] <= self.max_age]
        for t in self.tracks:
            if step - t["last"] > self.max_age:
                self._finish(t)
        self.tracks = live
        ious = iou_matrix([t["box"] for t in live], boxes)
        pairs = sorted(((ious[i, j], i, j) for i in range(len(live)) for j in range(len(boxes))), reverse=True)
        used_t, used_b, matched = set(), set(), {}
        for v, i, j in pairs:
            if v < self.iou_thr:
                break
            if i not in used_t and j not in used_b:
                used_t.add(i), used_b.add(j)
                matched[j] = live[i]
        for j, box in enumerate(boxes):
            t = matched.get(j)
            if t is None:
                t = {"pid": self.next_pid, "crops": []}
                self.next_pid += 1
                self.tracks.append(t)
            t["box"], t["last"] = box, step
            t["crops"].append(crop_person(frame, box))
            if len(t["crops"]) >= self.max_len:           # long track: emit a piece, keep going
                self._finish(t)

    def close(self):
        for t in self.tracks:
            self._finish(t)
        self.tracks = []


# ----------------------------------------------------------------------------- mask clean-up and sharpness
def keep_target(m):
    """
    DeepLabV3 marks every person in the crop, so a neighbour at the side would survive the cut-out.
    The tracked person is always in the middle of the crop (the crop is centred on their box), so keep the
    mask piece that covers the middle most, plus any piece lying mostly inside the middle band (a head or
    foot that came out as a separate piece); everything else is erased. m: uint8 [h, w] soft mask.
    """
    h, w = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m >= 128).astype(np.uint8), connectivity=8)
    if n <= 2:                                            # background + at most one piece: nothing to remove
        return m
    band = np.zeros((h, w), bool)
    band[int(h * 0.1):int(h * 0.9), int(w * 0.3):int(w * 0.7)] = True
    inside = np.bincount(lab[band].ravel(), minlength=n)
    inside[0] = 0
    main = int(inside.argmax())
    keep = np.zeros(n, bool)
    keep[main] = True
    keep |= (inside >= 0.5 * stats[:, cv2.CC_STAT_AREA]) & (np.arange(n) > 0)
    k = keep[lab].astype(np.uint8)
    k = cv2.dilate(k, np.ones((3, 3), np.uint8))           # keep the soft edge around the kept pieces
    return (m * k).astype(np.uint8)


def sharpness(crops):
    """Median over frames of the variance of the Laplacian (high = sharp, low = blurry). crops [n, H, W, 3]."""
    v = [cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for c in crops[::4]]
    return float(np.median(v))


# ----------------------------------------------------------------------------- writer
def npy_header(shape):
    d = "{'descr': '|u1', 'fortran_order': False, 'shape': %s, }" % (repr(tuple(int(s) for s in shape)),)
    pad = HEADER_BYTES - 10 - len(d) - 1
    assert pad >= 0, "header too long"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", HEADER_BYTES - 10) + (d + " " * pad + "\n").encode("latin1")


class CacheWriter:
    """Collects finished tracklet pieces, computes masks in batches, filters, and appends to the cache files."""

    def __init__(self, out, device, min_cover=0.15, max_cover=0.95, batch=96):
        self.out, self.device = Path(out), device
        self.min_cover, self.max_cover, self.batch = min_cover, max_cover, batch
        self.out.mkdir(parents=True, exist_ok=True)
        self.ff = open(self.out / "frames.npy", "wb")
        self.fm = open(self.out / "masks.npy", "wb")
        self.ff.write(npy_header((0, 3, H_HR, W_HR)))
        self.fm.write(npy_header((0, 1, H, W)))
        self.n = 0
        self.start, self.length, self.pid, self.cam, self.sharp = [], [], [], [], []
        self.pending, self.pending_frames = [], 0
        self.dropped = 0
        from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
        self.seg = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1).to(device).eval()
        self.cam_now, self.pid_offset = 0, 0

    def add(self, crops, pid):
        self.pending.append((np.stack(crops), self.pid_offset + pid, self.cam_now))
        self.pending_frames += len(crops)
        if self.pending_frames >= 512:
            self.flush()

    @torch.no_grad()
    def masks_for(self, frames):
        out = []
        for i in range(0, len(frames), self.batch):
            x = torch.from_numpy(frames[i:i + self.batch]).to(self.device).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(H_HR * 2, W_HR * 2), mode="bilinear", align_corners=False)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                logits = self.seg(normalise(x))["out"]
            p = logits.float().softmax(dim=1)[:, PERSON_VOC:PERSON_VOC + 1]
            p = F.interpolate(p, size=(H, W), mode="area")
            out.append((p * 255).round().to(torch.uint8).cpu().numpy())
        return np.concatenate(out)

    def flush(self):
        if not self.pending:
            return
        allf = np.concatenate([p[0] for p in self.pending])            # [N, 256, 128, 3]
        allm = self.masks_for(allf)                                     # [N, 1, 128, 64]
        k = 0
        for crops, pid, cam in self.pending:
            n = len(crops)
            m = np.stack([keep_target(x[0])[None] for x in allm[k:k + n]])
            k += n
            cover = (m >= 128).mean()
            if not (self.min_cover <= cover <= self.max_cover):
                self.dropped += 1
                continue
            self.ff.write(np.ascontiguousarray(crops.transpose(0, 3, 1, 2)).tobytes())
            self.fm.write(np.ascontiguousarray(m).tobytes())
            self.start.append(self.n), self.length.append(n), self.pid.append(pid), self.cam.append(cam)
            self.sharp.append(sharpness(crops))
            self.n += n
        self.pending, self.pending_frames = [], 0

    def close(self, step, sources):
        self.flush()
        for f, shape in ((self.ff, (self.n, 3, H_HR, W_HR)), (self.fm, (self.n, 1, H, W))):
            f.seek(0)
            f.write(npy_header(shape))
            f.close()
        np.savez(self.out / "meta.npz", start=np.array(self.start, np.int64), length=np.array(self.length, np.int64),
                 pid=np.array(self.pid, np.int64), cam=np.array(self.cam, np.int64), step=np.array(step),
                 sharp=np.array(self.sharp, np.float32),
                 sources=np.array(sources))


# ----------------------------------------------------------------------------- check pictures
def save_examples(out, n_show=12, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    meta = np.load(out / "meta.npz")
    frames = np.load(out / "frames.npy", mmap_mode="r")
    masks = np.load(out / "masks.npy", mmap_mode="r")
    if len(meta["start"]) == 0:
        return
    ex = out / "examples"
    ex.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(meta["start"]), size=min(n_show, len(meta["start"])), replace=False)
    fig, axes = plt.subplots(2, len(pick), figsize=(len(pick) * 1.2, 2 * 2.5))
    axes = np.array(axes).reshape(2, -1)
    for c, t in enumerate(pick):
        r = meta["start"][t] + meta["length"][t] // 2
        img = frames[r].transpose(1, 2, 0)
        m = cv2.resize(masks[r, 0], (W_HR, H_HR), interpolation=cv2.INTER_LINEAR)
        a = (m.astype(np.float32) / 255)[..., None]
        cut = (img * a + 128 * (1 - a)).astype(np.uint8)              # flat grey outside the person
        axes[0, c].imshow(img), axes[1, c].imshow(cut)
        for rr in range(2):
            axes[rr, c].set_xticks([]), axes[rr, c].set_yticks([])
        rgba = np.dstack([img, m])
        cv2.imwrite(str(ex / f"cutout_{c:02d}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    axes[0, 0].set_ylabel("crop"), axes[1, 0].set_ylabel("cut-out")
    fig.tight_layout()
    fig.savefig(ex / "check_cutouts.png", dpi=130)
    plt.close(fig)

    # blur ladder: one piece at each sharpness percentile, to choose a cut-off for training
    order = np.argsort(meta["sharp"])
    qs = [2, 5, 10, 15, 20, 30, 40, 50, 70, 90]
    pick = [order[min(len(order) - 1, int(q / 100 * len(order)))] for q in qs]
    fig, axes = plt.subplots(1, len(pick), figsize=(len(pick) * 1.2, 2.9))
    for ax, q, t in zip(np.atleast_1d(axes), qs, pick):
        r = meta["start"][t] + meta["length"][t] // 2
        ax.imshow(frames[r].transpose(1, 2, 0))
        ax.set_title(f"{q}%\n{meta['sharp'][t]:.0f}", fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("sharpness ladder: percentile and score (blurriest on the left)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ex / "check_sharpness.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", default="data/web/videos")
    p.add_argument("--mot", default="data/web/mot")
    p.add_argument("--out", default="data/mars/cache_hr/web_cutouts")
    p.add_argument("--step", type=int, default=2, help="use 1 of every N frames (2, as for MARS)")
    p.add_argument("--min-height", type=int, default=100, help="smallest person box, in pixels of the source")
    p.add_argument("--score", type=float, default=0.8, help="detector confidence needed")
    p.add_argument("--min-len", type=int, default=16)
    p.add_argument("--max-len", type=int, default=96)
    p.add_argument("--det-batch", type=int, default=4)
    p.add_argument("--max-sources", type=int, default=0, help="only the first N sources (quick test)")
    args = p.parse_args()

    out = Path(args.out)
    if (out / "meta.npz").exists():
        print(f"{out} already built; delete the folder to rebuild")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sources = find_sources(args.videos, args.mot)
    if args.max_sources:
        sources = sources[:args.max_sources]
    n_vid = sum(s[1] == "video" for s in sources)
    print(f"{len(sources)} sources ({n_vid} videos, {len(sources) - n_vid} MOT sequences) -> {out}")
    if not sources:
        return

    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    det = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, min_size=800, max_size=1333,
                                     box_score_thresh=args.score).to(device).eval()
    writer = CacheWriter(out, device)
    t_all = time.time()
    for si, (name, kind, path, fps) in enumerate(sources):
        t0, n_frames, before = time.time(), 0, (len(writer.start), writer.n)
        writer.cam_now = si
        tracker = Tracker(writer.add, min_len=args.min_len, max_len=args.max_len)
        batch = []

        def run(batch_frames, first_step):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                ins = [torch.from_numpy(fr).to(device).permute(2, 0, 1).float() / 255 for fr in batch_frames]
                outs = det(ins)
            for k, (fr, o) in enumerate(zip(batch_frames, outs)):
                keep = (o["labels"] == 1) & (o["scores"] >= args.score)
                boxes = clean_boxes(o["boxes"][keep].float().cpu().numpy(), fr.shape, args.min_height)
                tracker.update(boxes, fr, first_step + k)

        for fr in read_frames(kind, path, args.step):
            batch.append(fr)
            if len(batch) == args.det_batch:
                run(batch, n_frames)
                n_frames += len(batch)
                batch = []
        if batch:
            run(batch, n_frames)
            n_frames += len(batch)
        tracker.close()
        writer.pid_offset += tracker.next_pid
        writer.flush()
        got_t, got_f = len(writer.start) - before[0], writer.n - before[1]
        print(f"[{si + 1}/{len(sources)}] {name}: {n_frames} frames used -> {got_t} tracklets, {got_f} crops "
              f"({time.time() - t0:.0f} s)")

    writer.close(args.step, [s[0] for s in sources])
    meta = np.load(out / "meta.npz")
    n_tracks = len(np.unique(meta["pid"]))
    gb = (out / "frames.npy").stat().st_size / 1e9
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min: {len(meta['start'])} tracklet pieces from {n_tracks} tracks, "
          f"{writer.n} crops ({gb:.1f} GB); {writer.dropped} pieces dropped for bad masks.")
    print(f"Length per piece: median {int(np.median(meta['length']))}, max {int(meta['length'].max())} frames.")
    pc = np.percentile(meta["sharp"], [5, 10, 25, 50, 75])
    print("Sharpness (variance of Laplacian) at 5/10/25/50/75%: " + " / ".join(f"{v:.0f}" for v in pc))
    save_examples(out)
    print(f"Check pictures: {out / 'examples' / 'check_cutouts.png'} (+ transparent PNGs in the same folder)")
    with open(out / "summary.json", "w") as f:
        json.dump({"sources": len(sources), "pieces": int(len(meta["start"])), "tracks": int(n_tracks),
                   "crops": int(writer.n), "args": vars(args)}, f, indent=1)


if __name__ == "__main__":
    main()
