"""
EXP-046 (E10): does fine-tuned V-JEPA use the ORDER of frames (motion), or only appearance?
Scores the same trained model on the MARS test set four ways, nothing retrained:
  in order          the 16 frames as usual
  reversed          the clip played backwards (same frames, motion reversed)
  pairs shuffled    V-JEPA reads frames in pairs (2-frame tubes): the 8 pairs in random order, each pair intact
  frames shuffled   all 16 frames in random order
If the scores barely move, the model recognises people by appearance alone.
Run from the project root (jepa-reid):
    python scripts/eval_frame_shuffle.py --run vjepa_L_ft8_hr_cam_p32_all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_teacher_fingerprints import load_teacher  # noqa: E402

from jepa_reid.data.clip_augment import plain_clips
from jepa_reid.data.mars import load_cache
from jepa_reid.eval.vjepa_report import full_report
from jepa_reid.models.vjepa import CLIP_FRAMES, encode_regions

T = CLIP_FRAMES


@torch.no_grad()
def fingerprints(encoder, head, test, device, order, chunk=32, limit=0):
    Ts = test["frames_per_tracklet"]
    sel = torch.from_numpy(np.linspace(0, Ts - 1, T).round().astype(np.int64)).to(device)
    n = len(test["pid"]) if not limit else limit
    gen = torch.Generator(device="cpu").manual_seed(0)
    out = []
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        f = torch.from_numpy(np.array(test["frames"][i * Ts:j * Ts])).to(device).view(j - i, Ts, *test["frames"].shape[1:])
        x = f[:, sel]                                                       # [b, 16, ...] in time order
        if order == "reversed":
            x = x.flip(1)
        elif order == "pairs":
            perm = torch.stack([torch.randperm(T // 2, generator=gen) for _ in range(j - i)])      # [b, 8]
            idx = torch.stack([2 * perm, 2 * perm + 1], dim=2).flatten(1).to(device)              # pairs kept intact
            x = torch.gather(x, 1, idx.view(j - i, T, *([1] * (x.dim() - 2))).expand_as(x))
        elif order == "frames":
            idx = torch.stack([torch.randperm(T, generator=gen) for _ in range(j - i)]).to(device)
            x = torch.gather(x, 1, idx.view(j - i, T, *([1] * (x.dim() - 2))).expand_as(x))
        out.append(F.normalize(head.fingerprint(encode_regions(encoder, plain_clips(x))).float(), dim=1).cpu())
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--limit", type=int, default=0, help="only the first N test tracklets (smoke test: no scores)")
    args = p.parse_args()
    device = "cuda"
    encoder, head, cfg = load_teacher(args.run, device)
    test = load_cache(args.root, "test", cfg.get("cache", "cache_hr"))
    res = {}
    for order in ("in order", "reversed", "pairs", "frames"):
        f = fingerprints(encoder, head, test, device, order.split()[0] if order != "in order" else "in", limit=args.limit)
        if args.limit:
            print(f"  {order}: fingerprints {f.shape} OK (smoke test, not scored)")
            continue
        res[order] = full_report(f"{order:16s}", f, test)
    if not args.limit:
        out = Path("outputs/runs") / args.run / "frame_shuffle.json"
        out.write_text(json.dumps(res, indent=2))
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
