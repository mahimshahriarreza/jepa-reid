"""
EXP-045 (E4, step 1): fingerprints of every TRAINING tracklet from a fine-tuned V-JEPA model, used as the teacher
when the small Temporal LeJEPA model is distilled (train_tiny_supervised.py --distill).

No-leak rule: for runs on 525 people the teacher must itself have been trained on those 525 people only
(vjepa_ft8_hr_cam_p32, ViT-B). The ViT-L model (vjepa_L_ft8_hr_cam_p32_all) saw all 625 people, validation people
included, so it is only used as the teacher for the final 625-people retrain.

Each tracklet: 32 evenly spaced cached frames -> two interleaved 16-frame clips + their mirror images, the same
"2 clips + mirrored" readout as the test-time extras. Output (same tracklet order as data/mars/cache/train):
    outputs/runs/<run>/train_fingerprints_2clips_flip.npz   (fp [N, d] float32, pid, start)

Run from the project root (jepa-reid):
    python scripts/extract_teacher_fingerprints.py --run vjepa_ft8_hr_cam_p32
    python scripts/extract_teacher_fingerprints.py --run vjepa_L_ft8_hr_cam_p32_all
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_vjepa_finetune import gather  # noqa: E402  (16-frame gather from any cache)

from jepa_reid.data.clip_augment import plain_clips
from jepa_reid.data.mars import load_cache
from jepa_reid.models.vjepa import CENTRE_REGIONS, CLIP_FRAMES, encode_regions, load_vjepa
from jepa_reid.models.vjepa_head import head_from_checkpoint

T = CLIP_FRAMES


def load_teacher(run, device):
    d = Path("outputs/runs") / run
    cfg = json.loads((d / "config.json").read_text())
    encoder = load_vjepa(cfg.get("size", "base"), device)
    ck = torch.load(d / "best_val.pt", map_location="cpu", weights_only=False)
    missing, unexpected = encoder.load_state_dict(ck["encoder_trainable"], strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in {run}: {unexpected[:3]}")
    init = torch.load(Path("outputs/runs") / cfg["init_run"] / "best_val.pt", map_location="cpu", weights_only=False)
    D = encoder.embed_dim if hasattr(encoder, "embed_dim") else init["head"]["white_mu"].shape[0]
    head = head_from_checkpoint(init, D, CENTRE_REGIONS)          # architecture of the head it started from
    head.load_state_dict(ck["head"])                              # ... with the fine-tuned weights
    return encoder.eval(), head.to(device).eval(), cfg


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--chunk", type=int, default=16, help="tracklets per GPU pass")
    p.add_argument("--limit", type=int, default=0, help="only the first N tracklets (smoke test)")
    args = p.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    encoder, head, cfg = load_teacher(args.run, device)
    train = load_cache(args.root, "train", cfg.get("cache", "cache_hr"))
    n = len(train["pid"]) if not args.limit else min(args.limit, len(train["pid"]))
    print(f"Teacher {args.run} (ViT-{cfg.get('size', 'base')[0].upper()}, trained on "
          f"{'625' if cfg.get('train_all') else '525'} people): {n} training tracklets, 2 clips + mirrored")
    out, t0 = [], time.time()
    for i in range(0, n, args.chunk):
        j = min(n, i + args.chunk)
        pos = np.stack([s + np.linspace(0, L - 1, 2 * T).round().astype(np.int64)
                        for s, L in zip(train["start"][i:j], train["length"][i:j])])          # [b, 32] cache rows
        acc = 0
        for k in (0, 1):                                                                       # two interleaved clips
            x = gather(train, pos[:, k::2], "frames").to(device)                              # [b, 16, 3, H, W] uint8
            for flip in (False, True):
                xx = torch.flip(x, dims=[-1]) if flip else x
                acc = acc + F.normalize(head.fingerprint(encode_regions(encoder, plain_clips(xx))).float(), dim=1)
        out.append(F.normalize(acc, dim=1).cpu())
        if (i // args.chunk) % 50 == 0:
            print(f"  {j}/{n} tracklets ({time.time() - t0:.0f} s)", flush=True)
    fp = torch.cat(out).numpy().astype(np.float32)
    path = Path("outputs/runs") / args.run / ("train_fingerprints_2clips_flip.npz" if not args.limit else "train_fp_smoke.npz")
    np.savez(path, fp=fp, pid=train["pid"][:n], start=train["start"][:n])
    print(f"Saved {path}: {fp.shape} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
