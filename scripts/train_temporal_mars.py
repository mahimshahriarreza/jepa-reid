"""
Train Temporal LeJEPA on MARS -- set up to be directly comparable with train_mars.py (LeJEPA):
  same encoder, projector, SIGReg, lambda, augmentation recipe, optimiser, learning-rate schedule,
  images per step (96 clips x 8 frames = 768 = 128 frames x 6 views), steps per epoch, epochs,
  validation people, evaluation and checkpoint selection.
The ONE difference: the learning task (predict the future frames of a clip from its past frames,
instead of making crops of one frame agree).

Clips: 8 consecutive cached frames (the cache keeps every 2nd frame, so ~16 real frames, ~0.6 s):
4 past ("context", big crops) -> 4 future ("target", small crops). Every frame gets its own
random background, crop, flip and colours, so only the person carries over from past to future.

Run from the project root (jepa-reid):
    python scripts/train_temporal_mars.py --name mars_temporal_tiny
"""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from jepa_reid.data.gpu_augment import augment_once
from jepa_reid.data.mars import load_cache, load_split, train_frame_rows
from jepa_reid.eval.features import effective_rank
from jepa_reid.eval.mars_eval import describe, fingerprints, score
from jepa_reid.losses import SIGReg
from jepa_reid.models import vit_small, vit_tiny
from jepa_reid.models.temporal_lejepa import TemporalLeJEPA, temporal_loss


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--model", default="tiny", choices=["tiny", "small"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--clips", type=int, default=96, help="clips per step (x frames per clip = images per step)")
    p.add_argument("--n-ctx", type=int, default=4, help="past frames per clip")
    p.add_argument("--n-tgt", type=int, default=4, help="future frames to predict")
    p.add_argument("--pred-depth", type=int, default=2, help="predictor transformer layers")
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    # Augmentation: same recipe as the baseline (past frames = big crops, future frames = small crops)
    p.add_argument("--grey-p", type=float, default=0.4)
    p.add_argument("--channel-gain", type=float, default=0.2)
    p.add_argument("--global-scale", type=float, nargs=2, default=[0.3, 1.0])
    p.add_argument("--local-scale", type=float, nargs=2, default=[0.25, 0.5])
    p.add_argument("--centre", type=float, default=0.5)
    p.add_argument("--bg-swap-p", type=float, default=0.8)
    p.add_argument("--baseline-batch", type=int, default=128,
                   help="frames per step in train_mars.py; used to give both models the same steps per epoch")
    p.add_argument("--max-steps", type=int, default=0, help="stop each epoch after this many steps (quick tests)")
    return p.parse_args()


def clip_starts(cache, pids, window):
    """First cache row of every possible window of `window` consecutive frames, within one tracklet."""
    keep = np.isin(cache["pid"], pids) & (cache["length"] >= window)
    return np.concatenate([np.arange(s, s + n - window + 1)
                           for s, n in zip(cache["start"][keep], cache["length"][keep])])


def evaluate_all(encoder, val, test):
    encoder.eval()
    rv = score(fingerprints(encoder, val["frames"], len(val["pid"])), val["pid"], val["cam"], grouping=False)
    ft = fingerprints(encoder, test["frames"], len(test["pid"]))
    rt = score(ft, test["pid"], test["cam"], test["is_query"])
    encoder.train()
    return rv, rt, effective_rank(torch.from_numpy(ft[test["pid"] > 0]))


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- data
    train = load_cache(args.root, "train")
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    split = load_split(args.root)
    window = args.n_ctx + args.n_tgt
    starts = clip_starts(train, split["train_pids"], window)
    usable = (np.isin(train["pid"], split["train_pids"]) & (train["length"] >= window)).sum()
    total_tr = np.isin(train["pid"], split["train_pids"]).sum()
    # Same number of steps per epoch as the baseline (same compute, fair comparison)
    steps = len(train_frame_rows(train, split["train_pids"])) // args.baseline_batch
    if args.max_steps:
        steps = min(steps, args.max_steps)
    use_masks = args.bg_swap_p > 0
    print(f"{len(starts)} possible clips of {window} frames from {usable}/{total_tr} training tracklets "
          f"(shorter ones skipped); {args.clips} clips x {window} frames = {args.clips * window} images/step; "
          f"{steps} steps/epoch")

    def load_batch(clip_start):
        rows = clip_start[:, None] + np.arange(window)              # [clips, window]
        uniq, inv = np.unique(rows.ravel(), return_inverse=True)     # read each row once, in file order
        f = torch.from_numpy(train["frames"][uniq][inv]).pin_memory()
        m = torch.from_numpy(train["masks"][uniq][inv]).pin_memory() if use_masks else None
        return f, m

    # ---- model
    encoder = (vit_tiny() if args.model == "tiny" else vit_small()).to(device)
    model = TemporalLeJEPA(encoder, args.n_ctx, args.n_tgt, pred_depth=args.pred_depth).to(device)
    sigreg = SIGReg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    cols = ["epoch", "loss", "prediction", "copy_baseline", "sigreg", "lr",
            "val_rank1", "val_mAP", "val_rank1_camnorm", "val_mAP_camnorm",
            "test_rank1", "test_rank5", "test_mAP", "test_rank1_camnorm", "test_rank5_camnorm", "test_mAP_camnorm",
            "test_nn_same_cam", "test_nn_same_cam_camnorm", "nn_same_cam_chance", "eff_rank", "seconds"]
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()
    best = {"": -1.0, "_camnorm": -1.0}

    def do_eval(epoch, row):
        rv, rt, er = evaluate_all(encoder, val, test)
        row.update({f"val_{k}": rv[k] for k in ("rank1", "mAP", "rank1_camnorm", "mAP_camnorm")})
        row.update({f"test_{k}": rt[k] for k in ("rank1", "rank5", "mAP", "rank1_camnorm", "rank5_camnorm",
                                                 "mAP_camnorm", "nn_same_cam", "nn_same_cam_camnorm")})
        row.update(nn_same_cam_chance=rt["nn_same_cam_chance"], eff_rank=er)
        print("   " + describe("val ", rv))
        print("   " + describe("test", rt) + f"  eff.rank {er:.0f}")
        for suffix, fname in (("", "best_val.pt"), ("_camnorm", "best_val_camnorm.pt")):
            if rv["mAP" + suffix] > best[suffix]:
                best[suffix] = rv["mAP" + suffix]
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / fname)
                print(f"   new best validation mAP{suffix or ' (as is)'}: {rv['mAP' + suffix]:.1%} -> {fname}")

    print("epoch 0 (untrained):")
    row = {"epoch": 0, "seconds": 0}
    do_eval(0, row)
    log.writerow(row)

    aug = dict(bg_swap_p=args.bg_swap_p, grey_p=args.grey_p, channel_gain=args.channel_gain, centre=args.centre)
    start = time.time()
    prefetch = ThreadPoolExecutor(max_workers=1)
    for epoch in range(1, args.epochs + 1):
        sums = torch.zeros(4, device=device)
        nxt = prefetch.submit(load_batch, rng.choice(starts, args.clips))
        for step in range(steps):
            f_cpu, m_cpu = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch, rng.choice(starts, args.clips))
            frames = f_cpu.to(device, non_blocking=True).view(args.clips, window, *f_cpu.shape[1:])
            masks = m_cpu.to(device, non_blocking=True).view(args.clips, window, *m_cpu.shape[1:]) if use_masks else None
            c, t = args.n_ctx, args.n_tgt
            ctx = augment_once(frames[:, :c].flatten(0, 1), tuple(args.global_scale),
                               masks[:, :c].flatten(0, 1) if use_masks else None, **aug).view(args.clips, c, 3, 128, 64)
            tgt = augment_once(frames[:, c:].flatten(0, 1), tuple(args.local_scale),
                               masks[:, c:].flatten(0, 1) if use_masks else None, **aug).view(args.clips, t, 3, 128, 64)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z_ctx, z_tgt, pred = model(ctx, tgt)
            loss, prd, reg, copy = temporal_loss(z_ctx, z_tgt, pred, sigreg, args.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sums += torch.stack([loss.detach(), prd.detach(), copy, reg.detach()])
            if step % 500 == 0 and step:
                print(f"  epoch {epoch} step {step}/{steps} ({time.time() - start:.0f} s)")

        loss_m, prd_m, copy_m, reg_m = (sums / steps).tolist()
        row = {"epoch": epoch, "loss": loss_m, "prediction": prd_m, "copy_baseline": copy_m, "sigreg": reg_m,
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - start)}
        print(f"epoch {epoch:3d}: loss {loss_m:.4f}  prediction {prd_m:.4f} (copy-the-past {copy_m:.4f})  "
              f"sigreg {reg_m:.3f}  lr {row['lr']:.1e}  ({row['seconds']} s)")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            do_eval(epoch, row)
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / "last.pt")
        log.writerow(row)
        log_f.flush()
    log_f.close()

    print("\nFINAL (checkpoint chosen on validation people, scored on test):")
    final = {}
    for fname in ("best_val.pt", "best_val_camnorm.pt"):
        ckpt = torch.load(out / fname, map_location=device)
        model.load_state_dict(ckpt["model"])
        _, rt, _ = evaluate_all(encoder, val, test)
        final[fname] = {"epoch": ckpt["epoch"], **{k: float(v) for k, v in rt.items()}}
        print(f"  {fname} (epoch {ckpt['epoch']}): " + describe("test", rt))
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}")


if __name__ == "__main__":
    main()
