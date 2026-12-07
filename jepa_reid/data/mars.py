"""
MARS: official split files, memory-mapped frame caches, and the validation split.

Caches live in data/mars/cache/<name>/ (built by scripts/build_mars_cache.py):
  train/     every 2nd frame of every training tracklet (for training)
             frames.npy uint8 [N, 3, 128, 64], masks.npy uint8 [N, 1, 128, 64] (person masks)
             meta.npz: start, length (per tracklet, in cache rows), pid, cam
  val/       16 evenly spaced frames per tracklet of the VALIDATION people (for early stopping)
  test/      16 evenly spaced frames per test tracklet, junk removed (for the final scores)
             meta.npz: pid, cam, is_query
  split.json validation / training person ids

"Memory-mapped" (np.load(..., mmap_mode="r")): the array stays on disk and the operating
system reads only the rows we touch. The 6+ GB cache never has to fit in RAM.

MARS protocol: person id -1 = junk (removed), 0 = distractor (kept in the gallery, never a
correct match). Queries = rows listed in query_IDX; gallery = all other test tracklets.
"""

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

H, W = 128, 64          # size in the original cache (MARS images are 256x128, shrunk by half)
H_HR, W_HR = 256, 128   # full MARS resolution, used by the "cache_hr" cache
T_EVAL = 16             # frames per tracklet for fingerprints
T_EVAL_HR = 32          # frames stored per val/test tracklet in cache_hr (two interleaved 16-frame clips)
JUNK, DISTRACTOR = -1, 0


def load_info(root):
    info = Path(root) / "info"
    names = {s: [l.strip() for l in open(info / f"{s}_name.txt") if l.strip()] for s in ("train", "test")}
    tracks = {
        "train": loadmat(info / "tracks_train_info.mat")["track_train_info"].astype(np.int64),
        "test": loadmat(info / "tracks_test_info.mat")["track_test_info"].astype(np.int64),
    }
    tracks["train"][:, :2] -= 1   # frame indices -> 0-based, inclusive
    tracks["test"][:, :2] -= 1
    query_idx = loadmat(info / "query_IDX.mat")["query_IDX"].astype(np.int64).flatten() - 1
    return names, tracks, query_idx


def image_path(root, split, name):
    return Path(root) / f"bbox_{split}" / name[:4] / name


def even_indices(start, end, n=T_EVAL):
    """n frame indices spread evenly from start to end (inclusive)."""
    return np.linspace(start, end, n).round().astype(np.int64)


def make_split(train_pids, n_val=100, seed=0):
    """Hold out n_val training people for validation (early stopping)."""
    pids = np.unique(train_pids)
    rng = np.random.default_rng(seed)
    val = np.sort(rng.choice(pids, n_val, replace=False))
    return {"val_pids": val.tolist(), "train_pids": np.setdiff1d(pids, val).tolist(), "seed": seed}


def load_split(root):
    return json.loads((Path(root) / "cache" / "split.json").read_text())


class NpyRows:
    """
    Read rows of a big .npy file with ordinary file reads instead of a memory map.

    A memory map makes Windows count every part of the file the program has touched as the program's own
    memory (with the 65 GB full-resolution cache that fills 32 GB of RAM). Ordinary reads go through the
    normal file cache instead, which Windows shows as "Cached" and hands back whenever anything needs it.
    Supports what our code uses: len(), .shape, .dtype, x[i], x[a:b], x[int_array] (any order, repeats ok).
    """

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            self.shape, fortran, self.dtype = read(f)
            self.offset = f.tell()
        if fortran:
            raise ValueError(f"{path}: Fortran-ordered arrays are not supported")
        self.row_shape = tuple(self.shape[1:])
        self.row_bytes = int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize

    def __len__(self):
        return self.shape[0]

    def _read_run(self, f, start, n, out):
        f.seek(self.offset + start * self.row_bytes)
        f.readinto(memoryview(out).cast("B"))

    def __getitem__(self, idx):
        n_rows = self.shape[0]
        if isinstance(idx, (int, np.integer)):
            i = int(idx) + (n_rows if idx < 0 else 0)
            return self[np.array([i])][0]
        if isinstance(idx, slice):
            start, stop, step = idx.indices(n_rows)
            if step != 1:
                return self[np.arange(start, stop, step)]
            out = np.empty((max(0, stop - start),) + self.row_shape, dtype=self.dtype)
            if len(out):
                with open(self.path, "rb", buffering=0) as f:
                    self._read_run(f, start, len(out), out)
            return out
        idx = np.asarray(idx, dtype=np.int64)
        if idx.ndim != 1:
            raise IndexError("only 1-D row indices are supported")
        idx = np.where(idx < 0, idx + n_rows, idx)
        if len(idx) and (idx.min() < 0 or idx.max() >= n_rows):
            raise IndexError("row index out of range")
        uniq, inv = np.unique(idx, return_inverse=True)
        buf = np.empty((len(uniq),) + self.row_shape, dtype=self.dtype)
        if len(uniq):
            breaks = np.flatnonzero(np.diff(uniq) != 1) + 1           # consecutive rows -> one read
            with open(self.path, "rb", buffering=0) as f:
                for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(uniq)]):
                    self._read_run(f, int(uniq[a]), int(b - a), buf[a:b])
        return buf[inv]


class CombinedRows:
    """Two row arrays (e.g. MARS and iLIDS-VID frames) behaving as one: rows [0, len(a)) come from a,
    the rest from b. Supports the same indexing as NpyRows."""

    def __init__(self, a, b):
        if tuple(a.shape[1:]) != tuple(b.shape[1:]):
            raise ValueError(f"row shapes differ: {a.shape[1:]} vs {b.shape[1:]}")
        self.a, self.b, self.n_a = a, b, len(a)
        self.shape = (len(a) + len(b),) + tuple(a.shape[1:])
        self.dtype = a.dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            i = int(idx) + (self.shape[0] if idx < 0 else 0)
            return self.a[i] if i < self.n_a else self.b[i - self.n_a]
        if isinstance(idx, slice):
            idx = np.arange(*idx.indices(self.shape[0]))
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx),) + self.shape[1:], dtype=self.dtype)
        in_a = idx < self.n_a
        if in_a.any():
            out[in_a] = np.asarray(self.a[idx[in_a]])
        if (~in_a).any():
            out[~in_a] = np.asarray(self.b[idx[~in_a] - self.n_a])
        return out


def add_extra_training(train, extra):
    """Append another training cache (same format: frames, masks, start, length, pid, cam) after MARS."""
    n_rows = len(train["frames"])
    out = dict(train)
    out["frames"] = CombinedRows(train["frames"], extra["frames"])
    out["masks"] = CombinedRows(train["masks"], extra["masks"])
    out["start"] = np.r_[train["start"], extra["start"] + n_rows]
    for k in ("length", "pid", "cam"):
        out[k] = np.r_[train[k], extra[k]]
    return out


def load_cache(root, name, cache="cache"):
    """cache="cache": the original 128x64 cache; cache="cache_hr": full 256x128 resolution.
    cache_hr/train has no masks of its own: its rows are the same frames as cache/train, so the
    128x64 masks from there are used (the augmentation enlarges them to the frame size)."""
    d = Path(root) / cache / name
    meta = np.load(d / "meta.npz")
    out = {k: meta[k] for k in meta.files}
    # the big full-resolution caches are read with plain file reads (see NpyRows); the old one stays memory-mapped
    open_rows = (lambda f: NpyRows(f)) if cache != "cache" else (lambda f: np.load(f, mmap_mode="r"))
    out["frames"] = open_rows(d / "frames.npy")
    masks = d / "masks.npy"
    if not masks.exists() and cache != "cache":
        masks = Path(root) / "cache" / name / "masks.npy"
    if masks.exists():
        out["masks"] = open_rows(masks)
        if len(out["masks"]) != len(out["frames"]):
            raise RuntimeError(f"{masks} has {len(out['masks'])} rows but {d} has {len(out['frames'])} frames")
    out["frames_per_tracklet"] = len(out["frames"]) // len(out["pid"]) if "start" not in out else None
    return out


class EveryOtherFrame:
    """The full-resolution val/test caches store 32 evenly spaced frames per tracklet; the 128x64 caches store 16
    evenly spaced ones. This view shows, per tracklet, the 16 full-resolution frames that are the same moments as the
    128x64 cache (positions round(linspace(0, 31, 16)) = 0, 2, ..., 14, 17, ..., 31), so code written for 16 frames
    per tracklet (rows [i*16:j*16]) reads full-resolution frames unchanged. Only slices are supported."""

    def __init__(self, rows, per_tracklet=32, keep=16):
        self.rows, self.n = rows, per_tracklet
        self.keep = keep
        self.pick = np.linspace(0, per_tracklet - 1, keep).round().astype(np.int64)
        self.shape = (len(rows) // per_tracklet * keep,) + tuple(rows.shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, sl):
        if not isinstance(sl, slice) or sl.step not in (None, 1):
            raise TypeError("EveryOtherFrame supports plain slices only")
        a, b, _ = sl.indices(self.shape[0])
        if a % self.keep or b % self.keep:
            raise ValueError("EveryOtherFrame reads whole tracklets only")
        ta, tb = a // self.keep, b // self.keep
        x = np.asarray(self.rows[ta * self.n:tb * self.n])
        return x.reshape(tb - ta, self.n, *x.shape[1:])[:, self.pick].reshape(-1, *x.shape[1:])


def load_eval_cache(root, name, hr=False):
    """val/test cache with 16 frames per tracklet: 128x64 (hr=False) or every second of the 32 full-resolution
    256x128 frames (hr=True). Same tracklets in the same order either way."""
    if not hr:
        return load_cache(root, name)
    c = load_cache(root, name, "cache_hr")
    small = load_cache(root, name)
    if not np.array_equal(c["pid"], small["pid"]) or not np.array_equal(c["cam"], small["cam"]):
        raise RuntimeError(f"cache_hr/{name} is not in the same tracklet order as cache/{name}")
    c["frames"] = EveryOtherFrame(c["frames"], len(c["frames"]) // len(c["pid"]))
    c["frames_per_tracklet"] = 16
    return c


def fit_masks(masks_u8, frames_u8):
    """Masks are stored at 128x64; full-resolution frames are 256x128: enlarge the masks to the frames' size."""
    import torch.nn.functional as F
    if masks_u8 is None or masks_u8.shape[-2:] == frames_u8.shape[-2:]:
        return masks_u8
    return F.interpolate(masks_u8.float(), size=frames_u8.shape[-2:], mode="bilinear",
                         align_corners=False).round().clamp(0, 255).to(masks_u8.dtype)


def make_encoder(model="tiny", hr=False):
    """ViT-Tiny/Small. 128x64 input with 8x8 patches, or (hr) 256x128 input with 16x16 patches: both give 16x8 = 128
    tokens, so the cost per image grows only with the model's width."""
    from jepa_reid.models.vit import vit_small, vit_tiny
    kw = dict(img_size=(256, 128), patch_size=16) if hr else {}
    return vit_tiny(**kw) if model == "tiny" else vit_small(**kw)


def train_frame_rows(cache, pids):
    """Cache rows of every frame belonging to tracklets of the given people."""
    keep = np.isin(cache["pid"], pids)
    return np.concatenate([np.arange(s, s + n) for s, n in zip(cache["start"][keep], cache["length"][keep])])
