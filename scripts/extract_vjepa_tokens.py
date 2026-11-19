"""
Run frozen V-JEPA 2.1 ONCE over MARS and save region tokens, so heads can be trained in minutes.

Saved to data/mars/cache/vjepa_<size>_r12/ (float16, memory-mapped):
  train_tokens.npy  [N_train, V, 8, 12, D]  training people's tracklets; version 0 = plain clip,
                                            versions 1..V-1 = clip-consistent augmentations
                                            (crop/flip, camera-tint colours, background swap)
  train_meta.npz    tracklet row (in the train cache), pid, cam
  val_tokens.npy    [N_val, 8, 12, D]        validation people (plain clips, from the val cache)
  test_tokens.npy   [N_test, 8, 12, D]       test tracklets (plain clips, from the test cache)
Each clip = 16 evenly spaced frames of the tracklet, enlarged to 256x128.
Disk: about 5.7 GB for ViT-B with V=4. Safe to re-run: finished files are skipped.

Run from the project root (jepa-reid):
    python scripts/extract_vjepa_tokens.py
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from jepa_reid.data.clip_augment import augment_clips, plain_clips
from jepa_reid.data.mars import load_cache, load_split
from jepa_reid.models.vjepa import CLIP_FRAMES, N_REGIONS, N_SLOTS, load_vjepa, region_tokens, token_dir


def run(encoder, out_file, n, get_batch, versions, chunk):
    if out_file.exists():
        print(f"[{out_file.name}] already exists, skipping")
        return
    D = encoder.embed_dim if hasattr(encoder, "embed_dim") else None
    tmp = out_file.with_suffix(".tmp.npy")
    arr = None
    start = time.time()
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        frames, masks = get_batch(i, j)                                   # uint8 on GPU
        outs = []
        for v in range(versions):
            clips = plain_clips(frames) if v == 0 else augment_clips(frames, masks)
            outs.append(region_tokens(encoder, clips))
        tok = torch.stack(outs, dim=1) if versions > 1 else outs[0]       # [b, V, 8, 8, D] or [b, 8, 8, D]
        if arr is None:
            D = tok.shape[-1]
            shape = (n, versions, N_SLOTS, N_REGIONS, D) if versions > 1 else (n, N_SLOTS, N_REGIONS, D)
            arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
        arr[i:j] = tok.cpu().numpy()
        if (i // chunk) % 50 == 0:
            print(f"  [{out_file.name}] {j}/{n} tracklets ({time.time() - start:.0f} s)")
    arr.flush()
    del arr
    tmp.rename(out_file)                                                  # only complete files get the real name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base", choices=["base", "large"])
    p.add_argument("--versions", type=int, default=4, help="1 plain + (V-1) augmented versions per training clip")
    p.add_argument("--chunk", type=int, default=16, help="tracklets per batch (lower if out of memory)")
    args = p.parse_args()
    device = "cuda"
    torch.manual_seed(0)
    out = token_dir(args.root, args.size)
    out.mkdir(parents=True, exist_ok=True)

    encoder = load_vjepa(args.size, device)
    T = CLIP_FRAMES

    # --- training people's tracklets (from the train cache: every 2nd frame, masks available)
    train, split = load_cache(args.root, "train"), load_split(args.root)
    tidx = np.nonzero(np.isin(train["pid"], split["train_pids"]))[0]
    rows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64)
                     for s, n in zip(train["start"][tidx], train["length"][tidx])])
    np.savez(out / "train_meta.npz", tidx=tidx, pid=train["pid"][tidx], cam=train["cam"][tidx])

    def train_batch(i, j):
        r = rows[i:j]
        uniq, inv = np.unique(r.ravel(), return_inverse=True)
        f = torch.from_numpy(np.array(train["frames"][uniq])[inv]).to(device).view(j - i, T, 3, 128, 64)
        m = torch.from_numpy(np.array(train["masks"][uniq])[inv]).to(device).view(j - i, T, 1, 128, 64)
        return f, m

    print(f"Training tracklets: {len(tidx)} x {args.versions} versions")
    run(encoder, out / "train_tokens.npy", len(tidx), train_batch, args.versions, args.chunk)

    # --- validation and test (plain clips; their caches already hold 16 frames per tracklet)
    for name in ("val", "test"):
        c = load_cache(args.root, name)

        def batch(i, j, c=c):
            f = torch.from_numpy(np.array(c["frames"][i * T:j * T])).to(device).view(j - i, T, 3, 128, 64)
            return f, None

        print(f"{name}: {len(c['pid'])} tracklets")
        run(encoder, out / f"{name}_tokens.npy", len(c["pid"]), batch, 1, args.chunk)
    print(f"Done. Tokens in {out}")


if __name__ == "__main__":
    main()
