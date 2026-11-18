"""
Continue training Temporal LeJEPA on MARS with CROSS-CAMERA PSEUDO-PAIRS (no identity labels).

Starting point: a trained Temporal LeJEPA checkpoint (--init).
Every --remine-every epochs, the current encoder fingerprints all training tracklets; tracklets in
different cameras that are each other's nearest neighbour (camera-normalised) become pseudo-pairs,
and the most confident --pair-frac of them are kept. (True labels are used ONLY to log how many
pairs are correct -- never to choose them.)

Each training step = the usual Temporal LeJEPA clips (past -> future prediction)
                   + --pairs-per-step pseudo-pairs: --frames-per-side frames from each tracklet,
                     each augmented separately; all frames of a pair must agree (LeJEPA-style
                     invariance, now across cameras).
Loss = (1 - lam) * (prediction + pair_weight * pair_agreement) + lam * SIGReg(all embeddings)

CONTROL: --pairs-per-step 0 gives identical extra training WITHOUT pairs, so any gain can be
attributed to the pairs, not to training longer.

Run from the project root (jepa-reid):
    python scripts/train_pseudo_mars.py --name mars_pseudo --init outputs/runs/mars_temporal_tiny/best_val.pt
    python scripts/train_pseudo_mars.py --name mars_pseudo_control --init outputs/runs/mars_temporal_tiny/best_val.pt --pairs-per-step 0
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
from jepa_reid.eval import camera_normalise
from jepa_reid.eval.features import effective_rank
from jepa_reid.eval.mars_eval import describe, fingerprints, score, tracklet_fingerprints
from jepa_reid.eval.pseudo_pairs import cross_camera_mutual_nn
from jepa_reid.losses import SIGReg
from jepa_reid.models import vit_small, vit_tiny
from jepa_reid.models.temporal_lejepa import TemporalLeJEPA


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", required=True, help="trained Temporal LeJEPA checkpoint to start from")
    p.add_argument("--root", default="data/mars")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--clips", type=int, default=96)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4, help="lower than from-scratch training: we are refining")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    # Pseudo-pairs
    p.add_argument("--pairs-per-step", type=int, default=48, help="0 = control run (no pairs)")
    p.add_argument("--frames-per-side", type=int, default=2)
    p.add_argument("--pair-frac", type=float, default=0.5, help="keep this share of the most confident pairs")
    p.add_argument("--pair-weight", type=float, default=1.0)
    p.add_argument("--remine-every", type=int, default=2)
    # Augmentation: same recipe as before
    p.add_argument("--grey-p", type=float, default=0.4)
    p.add_argument("--channel-gain", type=float, default=0.2)
    p.add_argument("--global-scale", type=float, nargs=2, default=[0.3, 1.0])
    p.add_argument("--local-scale", type=float, nargs=2, default=[0.25, 0.5])
    p.add_argument("--centre", type=float, default=0.5)
    p.add_argument("--bg-swap-p", type=float, default=0.8)
    p.add_argument("--baseline-batch", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=0)
    return p.parse_args()


def clip_starts(cache, pids, window):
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


def mine_pairs(encoder, train, tidx, frac):
    """Cross-camera mutual nearest neighbours (camera-normalised), most confident `frac` kept.
    Returns pairs as rows of the train cache's tracklet table, and their precision (logging only)."""
    encoder.eval()
    f = tracklet_fingerprints(encoder, train, tidx)
    encoder.train()
    cams = train["cam"][tidx]
    pairs, sims = cross_camera_mutual_nn(camera_normalise(f, cams), cams)
    keep = np.argsort(-sims)[:max(1, int(len(pairs) * frac))]
    pairs = tidx[pairs[keep]]                                    # -> tracklet rows in the train cache
    pids = train["pid"]
    precision = float((pids[pairs[:, 0]] == pids[pairs[:, 1]]).mean())   # grading only
    people = len(np.unique(pids[pairs.ravel()]))
    return pairs, precision, people


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- model from the checkpoint
    ckpt = torch.load(args.init, map_location=device)
    a = ckpt["args"]
    encoder = (vit_tiny() if a["model"] == "tiny" else vit_small()).to(device)
    model = TemporalLeJEPA(encoder, a["n_ctx"], a["n_tgt"], pred_depth=a.get("pred_depth", 2)).to(device)
    model.load_state_dict(ckpt["model"])
    n_ctx, n_tgt = a["n_ctx"], a["n_tgt"]
    window = n_ctx + n_tgt
    print(f"Starting from {args.init} (epoch {ckpt['epoch']})")

    # ---- data
    train = load_cache(args.root, "train")
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    split = load_split(args.root)
    starts = clip_starts(train, split["train_pids"], window)
    tidx = np.nonzero(np.isin(train["pid"], split["train_pids"]))[0]   # training tracklets
    steps = len(train_frame_rows(train, split["train_pids"])) // args.baseline_batch
    if args.max_steps:
        steps = min(steps, args.max_steps)
    use_pairs, k = args.pairs_per_step > 0, args.frames_per_side
    use_masks = args.bg_swap_p > 0
    print(f"{steps} steps/epoch; {args.clips} clips x {window} frames"
          + (f" + {args.pairs_per_step} pairs x {2 * k} frames per step" if use_pairs else " (CONTROL: no pairs)"))

    def read(rows):
        uniq, inv = np.unique(rows.ravel(), return_inverse=True)
        f = torch.from_numpy(np.array(train["frames"][uniq])[inv]).pin_memory()
        m = torch.from_numpy(np.array(train["masks"][uniq])[inv]).pin_memory() if use_masks else None
        return f, m

    def load_batch(pairs):
        rows = rng.choice(starts, args.clips)[:, None] + np.arange(window)          # [clips, window]
        if use_pairs:
            pick = pairs[rng.integers(0, len(pairs), args.pairs_per_step)]           # [P, 2] tracklets
            s, n = train["start"][pick], train["length"][pick]                          # [P, 2] each
            prow = s[..., None] + (rng.random((*pick.shape, k)) * n[..., None]).astype(np.int64)  # [P, 2, k]
            rows = np.concatenate([rows.ravel(), prow.ravel()])
        return read(rows)

    sigreg = SIGReg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    cols = ["epoch", "loss", "prediction", "pair_agreement", "sigreg", "lr", "pairs", "pair_precision", "pair_people",
            "val_rank1", "val_mAP", "val_rank1_camnorm", "val_mAP_camnorm",
            "test_rank1", "test_rank5", "test_mAP", "test_rank1_camnorm", "test_rank5_camnorm", "test_mAP_camnorm",
            "test_nn_same_cam", "test_nn_same_cam_camnorm", "nn_same_cam_chance", "eff_rank", "seconds"]
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()
    best = {"": -1.0, "_camnorm": -1.0}

    def do_eval(epoch, row):
        rv, rt, er = evaluate_all(encoder, val, test)
        row.update({f"val_{x}": rv[x] for x in ("rank1", "mAP", "rank1_camnorm", "mAP_camnorm")})
        row.update({f"test_{x}": rt[x] for x in ("rank1", "rank5", "mAP", "rank1_camnorm", "rank5_camnorm",
                                                 "mAP_camnorm", "nn_same_cam", "nn_same_cam_camnorm")})
        row.update(nn_same_cam_chance=rt["nn_same_cam_chance"], eff_rank=er)
        print("   " + describe("val ", rv))
        print("   " + describe("test", rt) + f"  eff.rank {er:.0f}")
        for suffix, fname in (("", "best_val.pt"), ("_camnorm", "best_val_camnorm.pt")):
            if rv["mAP" + suffix] > best[suffix]:
                best[suffix] = rv["mAP" + suffix]
                torch.save({"model": model.state_dict(), "args": {**a, **vars(args)}, "epoch": epoch}, out / fname)
                print(f"   new best validation mAP{suffix or ' (as is)'}: {rv['mAP' + suffix]:.1%} -> {fname}")

    print("epoch 0 (starting checkpoint):")
    row = {"epoch": 0, "seconds": 0}
    do_eval(0, row)
    log.writerow(row)

    aug = dict(bg_swap_p=args.bg_swap_p, grey_p=args.grey_p, channel_gain=args.channel_gain, centre=args.centre)
    pairs, precision, people = None, None, None
    start = time.time()
    prefetch = ThreadPoolExecutor(max_workers=1)
    for epoch in range(1, args.epochs + 1):
        if use_pairs and (epoch - 1) % args.remine_every == 0:
            pairs, precision, people = mine_pairs(encoder, train, tidx, args.pair_frac)
            print(f"  mined {len(pairs)} cross-camera pseudo-pairs covering {people} people "
                  f"({precision:.0%} correct -- checked with labels, for logging only)")
        sums = torch.zeros(4, device=device)
        nxt = prefetch.submit(load_batch, pairs)
        for step in range(steps):
            f_cpu, m_cpu = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch, pairs)
            frames = f_cpu.to(device, non_blocking=True)
            masks = m_cpu.to(device, non_blocking=True) if use_masks else None
            nc = args.clips * window
            clip_f = frames[:nc].view(args.clips, window, *frames.shape[1:])
            clip_m = masks[:nc].view(args.clips, window, *masks.shape[1:]) if use_masks else None
            ctx = augment_once(clip_f[:, :n_ctx].flatten(0, 1), tuple(args.global_scale),
                               clip_m[:, :n_ctx].flatten(0, 1) if use_masks else None, **aug)
            tgt = augment_once(clip_f[:, n_ctx:].flatten(0, 1), tuple(args.local_scale),
                               clip_m[:, n_ctx:].flatten(0, 1) if use_masks else None, **aug)
            parts = [ctx, tgt]
            if use_pairs:
                parts.append(augment_once(frames[nc:], tuple(args.global_scale),
                                          masks[nc:] if use_masks else None, **aug))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model.projector(model.encoder(torch.cat(parts)))
                z_ctx = z[:args.clips * n_ctx].view(args.clips, n_ctx, -1)
                z_tgt = z[args.clips * n_ctx:nc].view(args.clips, n_tgt, -1)
                pred = model.predictor(z_ctx)
            z, z_ctx, z_tgt, pred = z.float(), z_ctx.float(), z_tgt.float(), pred.float()
            prediction = (pred - z_tgt).pow(2).mean()
            if use_pairs:
                zp = z[nc:].view(args.pairs_per_step, 2 * k, -1)        # all frames of one pair together
                agreement = (zp - zp.mean(dim=1, keepdim=True)).pow(2).mean()
            else:
                agreement = torch.zeros((), device=device)
            reg = sigreg(z)
            loss = (1 - args.lam) * (prediction + args.pair_weight * agreement) + args.lam * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sums += torch.stack([loss.detach(), prediction.detach(), agreement.detach(), reg.detach()])
            if step % 500 == 0 and step:
                print(f"  epoch {epoch} step {step}/{steps} ({time.time() - start:.0f} s)")

        loss_m, prd_m, agr_m, reg_m = (sums / steps).tolist()
        row = {"epoch": epoch, "loss": loss_m, "prediction": prd_m, "pair_agreement": agr_m, "sigreg": reg_m,
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - start),
               "pairs": len(pairs) if use_pairs else 0, "pair_precision": precision, "pair_people": people}
        print(f"epoch {epoch:3d}: loss {loss_m:.4f}  prediction {prd_m:.4f}  pair agreement {agr_m:.4f}  "
              f"sigreg {reg_m:.3f}  lr {row['lr']:.1e}  ({row['seconds']} s)")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            do_eval(epoch, row)
        log.writerow(row)
        log_f.flush()
    log_f.close()

    print("\nFINAL (checkpoint chosen on validation people, scored on test):")
    final = {}
    for fname in ("best_val.pt", "best_val_camnorm.pt"):
        c = torch.load(out / fname, map_location=device)
        model.load_state_dict(c["model"])
        _, rt, _ = evaluate_all(encoder, val, test)
        final[fname] = {"epoch": c["epoch"], **{x: float(v) for x, v in rt.items()}}
        print(f"  {fname} (epoch {c['epoch']}): " + describe("test", rt))
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}")


if __name__ == "__main__":
    main()
