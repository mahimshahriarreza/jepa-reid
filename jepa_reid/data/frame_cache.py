"""
Load every iLIDS-VID frame into one uint8 tensor, once, and save it to disk.

Why: opening 42,000 PNG files one by one takes minutes and starves the GPU
(measured: ~185 frames/s from disk vs ~5,800 frames/s the GPU can train on).
As raw pixels the whole dataset is only ~1 GB, so it fits in memory -- even on the GPU.

Cache layout (all tensors):
  frames  uint8 [F, 3, 128, 64]   every frame of every clip, clips stored back to back
  start   [C]  index in `frames` where clip c begins
  length  [C]  number of frames in clip c
  pid     [C]  person number (from the folder name, e.g. person001 -> 1)
  cam     [C]  0 = cam1, 1 = cam2
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .ilidsvid import SEQ_DIR, build_clips


def _load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_frame_cache(root, cache_name="frames_cache.pt"):
    root = Path(root)
    path = root / cache_name
    if path.exists():
        return torch.load(path)

    print(f"Building frame cache (first run only) -> {path}")
    people = sorted(p.name for p in (root / SEQ_DIR / "cam1").iterdir() if p.is_dir())
    clips = build_clips(root, people)  # labels = person numbers
    paths, starts, lengths, pids, cams = [], [], [], [], []
    for frames, pid, cam in clips:
        starts.append(len(paths))
        lengths.append(len(frames))
        paths += frames
        pids.append(pid)
        cams.append(cam)

    with ThreadPoolExecutor(max_workers=8) as ex:  # read files in parallel
        imgs = list(ex.map(_load, paths))

    cache = {
        "frames": torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous(),
        "start": torch.tensor(starts),
        "length": torch.tensor(lengths),
        "pid": torch.tensor(pids),
        "cam": torch.tensor(cams),
    }
    torch.save(cache, path)
    print(f"  {len(paths)} frames, {cache['frames'].numel() / 1e9:.2f} GB")
    return cache


def select_clips(cache, people):
    """Indices of the clips (both cameras) that belong to the given people."""
    wanted = torch.tensor([int(p.replace("person", "")) for p in people])
    return torch.nonzero(torch.isin(cache["pid"], wanted)).flatten()


def frames_of_clips(cache, clip_idx):
    """All frame indices belonging to the given clips (for frame-level training)."""
    return torch.cat([torch.arange(cache["start"][c], cache["start"][c] + cache["length"][c])
                      for c in clip_idx.tolist()])


def even_frames(cache, clip_idx, num_frames=16):
    """[C, num_frames] frame indices spread evenly across each clip (test mode)."""
    rows = []
    for c in clip_idx.tolist():
        s, n = cache["start"][c].item(), cache["length"][c].item()
        rows.append(s + torch.linspace(0, n - 1, num_frames).round().long())
    return torch.stack(rows)
