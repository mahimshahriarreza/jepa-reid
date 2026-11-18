"""
Train the LeJEPA baseline on MARS with everything learned on iLIDS-VID:
  colour (camera-tint gains + greyscale), person-focused crops, background swap (person masks),
  camera normalisation at evaluation, and early stopping on VALIDATION people.

Training people: 525 (625 minus the 100 validation people in data/mars/cache/split.json).
Every `--eval-every` epochs: score validation and test (as is + camera-normalised).
Checkpoints: last.pt, best_val.pt (best validation mAP, as is), best_val_camnorm.pt
(best validation mAP, camera-normalised). At the end, both "best" checkpoints are scored on
test: those are the honest final results (chosen without looking at test).

Run from the project root (jepa-reid):
    python scripts/train_mars.py --name mars_lejepa_tiny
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

from jepa_reid.data.gpu_augment import make_views
from jepa_reid.data.mars import load_cache, load_split, train_frame_rows
from jepa_reid.eval.features import effective_rank
from jepa_reid.eval.mars_eval import describe, fingerprints, score
from jepa_reid.losses import SIGReg
from jepa_reid.models import vit_small, vit_tiny
from jepa_reid.models.lejepa import LeJEPA, lejepa_loss


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--model", default="tiny", choices=["tiny", "small"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n-global", type=int, default=2)
    p.add_argument("--n-local", type=int, default=4)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2, help="warm-up epochs")
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    # Augmentation: defaults = the best iLIDS-VID recipe (colour + crops + background swap)
    p.add_argument("--grey-p", type=float, default=0.4)
    p.add_argument("--channel-gain", type=float, default=0.2)
    p.add_argument("--local-scale", type=float, nargs=2, default=[0.25, 0.5])
    p.add_argument("--centre", type=float, default=0.5)
    p.add_argument("--bg-swap-p", type=float, default=0.8)
    p.add_argument("--max-steps", type=int, default=0, help="stop each epoch after this many steps (0 = full); for quick tests")
    return p.parse_args()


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

    # ---- data (memory-mapped: read from disk as needed)
    train = load_cache(args.root, "train")
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    split = load_split(args.root)
    rows = train_frame_rows(train, split["train_pids"])
    use_masks = args.bg_swap_p > 0
    if use_masks and "masks" not in train:
        raise SystemExit("Background swap needs data/mars/cache/train/masks.npy -- run build_mars_cache.py")
    steps = len(rows) // args.batch
    if args.max_steps:
        steps = min(steps, args.max_steps)
    print(f"{len(rows)} training frames ({len(split['train_pids'])} people), {steps} steps/epoch; "
          f"validation {len(val['pid'])} tracklets, test {len(test['pid'])} tracklets")

    def load_batch(idx):
        idx = np.sort(idx)  # reading in file order is faster
        f = torch.from_numpy(train["frames"][idx]).pin_memory()
        m = torch.from_numpy(train["masks"][idx]).pin_memory() if use_masks else None
        return f, m

    # ---- model
    encoder = (vit_tiny() if args.model == "tiny" else vit_small()).to(device)
    model = LeJEPA(encoder).to(device)
    sigreg = SIGReg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    cols = ["epoch", "loss", "invariance", "sigreg", "lr",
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

    start = time.time()
    prefetch = ThreadPoolExecutor(max_workers=1)  # loads the next batch while the GPU works
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(rows))
        nxt = prefetch.submit(load_batch, rows[order[:args.batch]])
        sums = torch.zeros(3, device=device)
        for step in range(steps):
            f_cpu, m_cpu = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch, rows[order[(step + 1) * args.batch:(step + 2) * args.batch]])
            frames = f_cpu.to(device, non_blocking=True)
            masks = m_cpu.to(device, non_blocking=True) if use_masks else None
            views = make_views(frames, args.n_global, args.n_local,
                               local_scale=tuple(args.local_scale), centre=args.centre,
                               grey_p=args.grey_p, channel_gain=args.channel_gain,
                               masks_u8=masks, bg_swap_p=args.bg_swap_p)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, z = model(views)
            loss, inv, reg = lejepa_loss(z, args.n_global, sigreg, args.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sums += torch.stack([loss.detach(), inv.detach(), reg.detach()])
            if step % 500 == 0 and step:
                print(f"  epoch {epoch} step {step}/{steps} ({time.time() - start:.0f} s)")

        loss_m, inv_m, reg_m = (sums / steps).tolist()
        row = {"epoch": epoch, "loss": loss_m, "invariance": inv_m, "sigreg": reg_m,
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - start)}
        print(f"epoch {epoch:3d}: loss {loss_m:.4f}  invariance {inv_m:.4f}  sigreg {reg_m:.3f}  "
              f"lr {row['lr']:.1e}  ({row['seconds']} s)")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            do_eval(epoch, row)
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / "last.pt")
        log.writerow(row)
        log_f.flush()
    log_f.close()

    # ---- honest final results: checkpoints chosen by validation, scored on test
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
