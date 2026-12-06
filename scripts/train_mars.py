"""
Train the LeJEPA baseline on MARS with everything learned on iLIDS-VID:
  colour (camera-tint gains + greyscale), person-focused crops, background swap (person masks),
  camera normalisation at evaluation, and early stopping on VALIDATION people.

Training people: 525 (625 minus the 100 validation people in data/mars/cache/split.json).
Every `--eval-every` epochs: score validation and test (as is + camera-normalised).
Checkpoints: last.pt, best_val.pt (best validation mAP, as is), best_val_camnorm.pt
(best validation mAP, camera-normalised). At the end, both "best" checkpoints are scored on
test: those are the honest final results (chosen without looking at test).

Optional --web <cache[,cache]>: also train on unlabelled person CUT-OUTS (web, MEVID, ...), exactly as
train_temporal_mars.py does: cut-out pictures replace part of each step's MARS pictures (capped by --web-max-frac),
so steps, pictures per step and epochs stay the same; the blurriest pieces are skipped (--min-sharp). With
--recipe v2 the colour recipe, the strong erasing (on the big views, like the temporal model's past frames) and the
varied cut-out outline/fill are the same as Temporal LeJEPA's v2, so the two objectives see identical data.

Run from the project root (jepa-reid):
    python scripts/train_mars.py --name mars_lejepa_tiny
    python scripts/train_mars.py --name mars_lejepa_tiny_mevid_v2 --web web_cutouts,web_mevid --recipe v2 --web-max-frac 0.34
"""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys

import numpy as np
import torch

from jepa_reid.data.gpu_augment import augment_once, make_views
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
    p.add_argument("--web", default="", help="unlabelled cut-out cache(s) in <root>/cache_hr, comma-separated")
    p.add_argument("--web-max-frac", type=float, default=0.5, help="at most this share of each step's pictures are cut-outs")
    p.add_argument("--min-sharp", type=float, default=18.0, help="skip cut-out pieces blurrier than this")
    p.add_argument("--recipe", default="v1", choices=["v1", "v2"], help="v2: same colour/erasing/cut-out recipe as Temporal LeJEPA v2")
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

    # ---- optional unlabelled cut-outs (same caches, filter and share rule as train_temporal_mars.py)
    web, web_rows, n_web = None, None, 0
    if args.web:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_temporal_mars import load_web
        web, per_cache = load_web(args.root, args.web)
        ok = web["sharp"] >= args.min_sharp
        web_rows = np.concatenate([np.arange(s, s + n) for s, n in zip(web["start"][ok], web["length"][ok])])
        prop = args.batch * len(web_rows) / (len(web_rows) + len(rows))
        n_web = int(round(min(prop, args.batch * args.web_max_frac)))
        print(f"Cut-outs (no labels) from {args.web} ({' + '.join(map(str, per_cache))} pieces): {ok.sum()} pieces after "
              f"the blur filter, {len(web_rows)} pictures -> {n_web} of the {args.batch} pictures per step are cut-outs "
              f"(by amount of data it would be {prop:.0f}; cap {args.web_max_frac:.0%}), {args.batch - n_web} MARS")
    n_mars = args.batch - n_web

    def load_batch(idx):
        idx = np.sort(idx)  # reading in file order is faster
        f = torch.from_numpy(train["frames"][idx]).pin_memory()
        m = torch.from_numpy(train["masks"][idx]).pin_memory() if use_masks else None
        if not n_web:
            return f, m, None, None
        w = np.sort(rng.choice(web_rows, n_web))
        return f, m, torch.from_numpy(np.asarray(web["frames"][w])).pin_memory(), \
            torch.from_numpy(np.asarray(web["masks"][w])).pin_memory()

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

    v2 = args.recipe == "v2"
    if v2:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_temporal_mars import random_erase
        print("Recipe v2: no brightness/contrast/saturation jitter, greyscale 5%, strong erasing on the big views, "
              "varied cut-out outline and fill")
    if n_web:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_temporal_mars import web_cutout_small, web_cutout_v2
        cut = web_cutout_v2 if v2 else web_cutout_small

    def views_v2(x_u8, m_u8, bg_swap):
        """Same views as make_views, built from augment_once so the v2 colour recipe matches Temporal LeJEPA v2."""
        vs = []
        for i in range(args.n_global + args.n_local):
            scale = (0.3, 1.0) if i < args.n_global else tuple(args.local_scale)
            v = augment_once(x_u8, scale, m_u8, bg_swap_p=bg_swap, grey_p=0.05, channel_gain=args.channel_gain,
                             centre=args.centre, jitter_strength=0.0)
            if i < args.n_global:
                v = random_erase(v)                       # like the temporal model's past (big) frames
            vs.append(v)
        return torch.stack(vs)

    def views_v1(x_u8, m_u8, bg_swap):
        return make_views(x_u8, args.n_global, args.n_local, local_scale=tuple(args.local_scale), centre=args.centre,
                          grey_p=args.grey_p, channel_gain=args.channel_gain, masks_u8=m_u8, bg_swap_p=bg_swap)

    make = views_v2 if v2 else views_v1
    start = time.time()
    prefetch = ThreadPoolExecutor(max_workers=1)  # loads the next batch while the GPU works
    for epoch in range(1, args.epochs + 1):
        if n_web:                                     # MARS pictures drawn at random each step, like the temporal script
            batches = [rng.choice(rows, n_mars) for _ in range(steps)]
        else:
            order = rng.permutation(len(rows))
            batches = [rows[order[k * args.batch:(k + 1) * args.batch]] for k in range(steps)]
        nxt = prefetch.submit(load_batch, batches[0])
        sums = torch.zeros(3, device=device)
        for step in range(steps):
            f_cpu, m_cpu, wf_cpu, wm_cpu = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch, batches[step + 1])
            frames = f_cpu.to(device, non_blocking=True)
            masks = m_cpu.to(device, non_blocking=True) if use_masks else None
            views = make(frames, masks, args.bg_swap_p if use_masks else 0.0)
            if n_web:                                 # cut-outs: no background to swap
                wf = cut(wf_cpu.to(device, non_blocking=True), wm_cpu.to(device, non_blocking=True))
                views = torch.cat([views, make(wf, None, 0.0)], dim=1)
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
