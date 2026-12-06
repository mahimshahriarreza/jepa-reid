"""
EXP-021: give OUR Temporal LeJEPA (ViT-Tiny) the same supervised treatment as V-JEPA.

Question: how much of the final result comes from V-JEPA's pretraining, and how much from the labels?
And does our own temporal self-supervised pretraining give a better starting point than random weights?

Same recipe as the V-JEPA runs:
  * identity labels of the 525 training people only (validation and test people never seen)
  * P people x K tracklets per step (PK sampling), ID loss (label smoothing) + batch-hard triplet
  * augmentation: background swap, crops, colours (the same per-frame recipe Temporal LeJEPA trained with),
    frames drawn from a random time window of each tracklet
  * validation people pick the epoch; test scored once at the end, plain and re-ranked (k1=20, lam=0.1)
Differences that come from the model itself: ViT-Tiny is small (5.5M parameters), so ALL of it is
fine-tuned; it reads single frames, so a clip's fingerprint = the average over its frames.
"BNNeck" (Luo et al. 2019): triplet on the raw fingerprint, ID loss after a BatchNorm layer; the BatchNorm
output is the search fingerprint.

EXP-026, the rematch: the same extra tricks that took V-JEPA from 68% to 80% --
  --erase-p 0.5     random erasing (one random rectangle per frame filled with noise)
  --cam-adv 0.3     camera-adversarial loss (gradient reversal, ramped up over training)
  --train-all       all 625 training people; then --stop-epoch E reproduces the epoch validation chose
  test extras       all 32 stored frames per tracklet (from cache_hr, shrunk to 128x64), and mirrored frames
ViT-Tiny keeps its native 128x64 input: its position information was learned at that size.

Two runs answer the question (same settings, only the starting weights differ):
    python scripts/train_tiny_supervised.py --name tiny_sup_temporal --init outputs/runs/mars_temporal_tiny/best_val.pt
    python scripts/train_tiny_supervised.py --name tiny_sup_scratch --init none
Run from the project root (jepa-reid).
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
import torch.nn as nn
import torch.nn.functional as F

from jepa_reid.data.gpu_augment import augment_once, normalise
from jepa_reid.data.mars import load_cache, load_split
from jepa_reid.eval import evaluate
from jepa_reid.eval.mars_eval import describe, fingerprints, score
from jepa_reid.eval.rerank import k_reciprocal_rerank
from jepa_reid.eval.vjepa_report import full_report
from jepa_reid.models import vit_small, vit_tiny


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", required=True, help="Temporal LeJEPA checkpoint, or 'none' for random weights")
    p.add_argument("--root", default="data/mars")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--P", type=int, default=32, help="people per step")
    p.add_argument("--K", type=int, default=4, help="tracklets per person per step")
    p.add_argument("--frames", type=int, default=4, help="frames per tracklet per step")
    p.add_argument("--min-window", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--smooth", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=2)
    # augmentation: the recipe Temporal LeJEPA was trained with
    p.add_argument("--scale", type=float, nargs=2, default=[0.3, 1.0])
    p.add_argument("--grey-p", type=float, default=0.4)
    p.add_argument("--channel-gain", type=float, default=0.2)
    p.add_argument("--centre", type=float, default=0.5)
    p.add_argument("--bg-swap-p", type=float, default=0.8)
    p.add_argument("--erase-p", type=float, default=0.0, help="random erasing probability per frame")
    p.add_argument("--cam-adv", type=float, default=0.0, help="camera-adversarial loss weight (0 = off)")
    p.add_argument("--train-all", action="store_true", help="train on all 625 people; no validation")
    p.add_argument("--stop-epoch", type=int, default=None,
                   help="stop after this epoch (the schedule still spans --epochs); used with --train-all")
    p.add_argument("--hr-cache", default="cache_hr", help="cache with 32 frames per test tracklet for test extras")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--triplet-center", default="none", choices=["none", "batch", "cam"],
                   help="before the triplet loss, remove the batch's average fingerprint (batch) or each camera's "
                        "average fingerprint within the batch (cam). Only the triplet sees this; ID loss, BNNeck, "
                        "camera loss and testing are unchanged.")
    return p.parse_args()


class GradReverse(torch.autograd.Function):
    """Identity forward; gradient times -alpha backward (camera-adversarial training)."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def random_erase(x, p, area=(0.02, 0.33)):
    """Per image: with probability p, fill one random rectangle with noise. x: normalised [N, 3, H, W]."""
    N, _, H, W = x.shape
    dev = x.device
    a = torch.empty(N, device=dev).uniform_(*area)
    r = torch.empty(N, device=dev).uniform_(math.log(0.3), math.log(3.3)).exp()
    eh, ew = (a * r).sqrt().clamp(max=1.0) * H, (a / r).sqrt().clamp(max=1.0) * W
    y0, x0 = torch.rand(N, device=dev) * (H - eh), torch.rand(N, device=dev) * (W - ew)
    ys, xs = torch.arange(H, device=dev).view(1, H, 1), torch.arange(W, device=dev).view(1, 1, W)
    box = ((ys >= y0.view(N, 1, 1)) & (ys < (y0 + eh).view(N, 1, 1)) &
           (xs >= x0.view(N, 1, 1)) & (xs < (x0 + ew).view(N, 1, 1)) & (torch.rand(N, 1, 1, device=dev) < p))
    return torch.where(box.unsqueeze(1), torch.randn_like(x), x)


def batch_hard_triplet(f, labels, margin):
    f = F.normalize(f, dim=1)
    d = 1 - f @ f.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(f), dtype=torch.bool, device=f.device)
    hardest_pos = d.masked_fill(~same | eye, -1.0).max(dim=1).values
    hardest_neg = d.masked_fill(same, 9.0).min(dim=1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean(), (hardest_pos < hardest_neg).float().mean()


def centre_for_triplet(f, cams, mode):
    """Remove a shared offset before the triplet loss: when pretrained fingerprints carry a strong common or
    per-camera shift, all cosine distances shrink together and the triplet sits at its margin."""
    if mode == "batch":
        return f - f.mean(dim=0, keepdim=True)
    if mode == "cam":
        out = f.clone()
        for c in cams.unique():
            sel = cams == c
            if sel.sum() >= 2:
                out[sel] = f[sel] - f[sel].mean(dim=0, keepdim=True)
        return out
    return f


def build_encoder(init, device):
    if init.lower() == "none":
        print("Starting from RANDOM weights (control run)")
        return vit_tiny().to(device), "random"
    ckpt = torch.load(init, map_location="cpu")
    a = ckpt["args"]
    encoder = vit_tiny() if a.get("model", "tiny") == "tiny" else vit_small()
    weights = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    if not weights:
        raise RuntimeError(f"{init} holds no 'encoder.' weights -- is it a Temporal LeJEPA checkpoint?")
    encoder.load_state_dict(weights)                     # strict: every encoder weight must be there
    print(f"Starting from {init} (epoch {ckpt.get('epoch')}): the encoder only; projector and predictor dropped")
    return encoder.to(device), "pretrained"


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- data: the same 525 training people as every other run
    train, split = load_cache(args.root, "train"), load_split(args.root)
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    people = split["train_pids"] + (split["val_pids"] if args.train_all else [])
    tidx = np.nonzero(np.isin(train["pid"], people))[0]
    classes, label = np.unique(train["pid"][tidx], return_inverse=True)
    C = len(classes)
    by_class = [np.nonzero(label == c)[0] for c in range(C)]
    starts, lengths = train["start"][tidx], train["length"][tidx]
    cam_ids, cam_label = np.unique(train["cam"][tidx], return_inverse=True)
    cam_chance = np.bincount(cam_label).max() / len(cam_label)
    print(f"{len(tidx)} training tracklets of {C} people; val {len(val['pid'])}, test {len(test['pid'])} tracklets")

    # ---- model: encoder + BNNeck + classifier, all trained
    encoder, start_kind = build_encoder(args.init, device)
    bnneck = nn.BatchNorm1d(encoder.dim).to(device)
    bnneck.bias.requires_grad_(False)                    # standard BNNeck: no shift
    classifier = nn.Linear(encoder.dim, C, bias=False).to(device)
    nn.init.normal_(classifier.weight, std=0.001)
    cam_clf = nn.Sequential(nn.Linear(encoder.dim, 256), nn.ReLU(), nn.Linear(256, len(cam_ids))).to(device)
    mods = (encoder, bnneck, classifier) + ((cam_clf,) if args.cam_adv > 0 else ())
    params = [p for m in mods for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    B = args.P * args.K
    steps = len(tidx) // B
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    print(f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters; {args.P} people x {args.K} tracklets x "
          f"{args.frames} frames per step; {steps} steps/epoch")

    def search_fn(x):                                    # per-frame search fingerprint (BatchNorm is per-frame
        return bnneck(encoder(x))                        # affine in eval mode, so averaging over frames commutes)

    def fps(cache):
        encoder.eval(), bnneck.eval()
        f = fingerprints(search_fn, cache["frames"], len(cache["pid"]))
        encoder.train(), bnneck.train()
        return f

    def load_batch():
        people = rng.choice(C, args.P, replace=False)
        idx = np.concatenate([rng.choice(by_class[c], args.K, replace=len(by_class[c]) < args.K) for c in people])
        rows = []
        for i in idx:                                    # frames from a random time window of each tracklet
            n = lengths[i]
            w = max(1, int(round(n * rng.uniform(args.min_window, 1.0))))
            a = rng.integers(0, n - w + 1)
            rows.append(starts[i] + a + np.sort(rng.choice(w, args.frames, replace=w < args.frames)))
        rows = np.stack(rows)
        uniq, inv = np.unique(rows.ravel(), return_inverse=True)
        f = torch.from_numpy(np.array(train["frames"][uniq])[inv]).pin_memory()
        m = torch.from_numpy(np.array(train["masks"][uniq])[inv]).pin_memory()
        return f, m, torch.from_numpy(label[idx]), torch.from_numpy(cam_label[idx])

    log_f = open(out / "log.csv", "w", newline="")
    cols = ["epoch", "loss", "id_loss", "train_acc", "triplet", "triplet_solved", "val_rank1", "val_mAP", "seconds"]
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()

    def save_best(epoch):
        torch.save({"encoder": encoder.state_dict(), "bnneck": bnneck.state_dict(), "args": vars(args),
                    "epoch": epoch}, out / "best_val.pt")

    start = time.time()
    if args.train_all:
        print("Training on all 625 people: no validation; using epoch", args.stop_epoch or args.epochs)
    elif start_kind == "pretrained":                     # the label-free starting point, for comparison
        rv = score(fingerprints(lambda x: encoder(x), val["frames"], len(val["pid"])), val["pid"], val["cam"],
                   grouping=False)
        print("epoch  0 (Temporal LeJEPA encoder, no labels yet)\n   " + describe("val ", rv))
    best, aug = -1.0, dict(bg_swap_p=args.bg_swap_p, grey_p=args.grey_p, channel_gain=args.channel_gain,
                           centre=args.centre)
    prefetch = ThreadPoolExecutor(max_workers=1)
    last_epoch = args.stop_epoch or args.epochs
    for epoch in range(1, last_epoch + 1):
        sums, t_epoch = np.zeros(6), time.time()
        nxt = prefetch.submit(load_batch)
        for step in range(steps):
            f_cpu, m_cpu, y, ycam = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch)
            frames, masks = f_cpu.to(device, non_blocking=True), m_cpu.to(device, non_blocking=True)
            y, ycam = y.to(device), ycam.to(device)
            x = augment_once(frames, tuple(args.scale), masks, **aug)                  # [B * frames, 3, 128, 64]
            if args.erase_p > 0:
                x = random_erase(x, args.erase_p)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                per_frame = encoder(x)
            feat = per_frame.float().view(B, args.frames, -1).mean(dim=1)               # clip fingerprint
            logits = classifier(bnneck(feat))
            id_loss = F.cross_entropy(logits, y, label_smoothing=args.smooth)
            tri, solved = batch_hard_triplet(centre_for_triplet(feat, ycam, args.triplet_center), y, args.margin)
            loss = id_loss + tri
            cam_acc = torch.zeros((), device=device)
            if args.cam_adv > 0:
                prog = ((epoch - 1) * steps + step) / total
                alpha = 2.0 / (1.0 + math.exp(-10.0 * prog)) - 1.0
                cam_logits = cam_clf(GradReverse.apply(feat, alpha))
                loss = loss + args.cam_adv * F.cross_entropy(cam_logits, ycam)
                cam_acc = (cam_logits.argmax(dim=1) == ycam).float().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
            opt.step()
            sched.step()
            acc = (logits.argmax(dim=1) == y).float().mean()
            sums += [loss.item(), id_loss.item(), acc.item(), tri.item(), solved.item(), cam_acc.item()]
            if epoch == 1 and step == 19:
                per_step = (time.time() - t_epoch) / 20
                print(f"  first 20 steps: {per_step:.2f} s/step -> about {per_step * steps * args.epochs / 60:.0f} min "
                      f"of training (plus evaluation); peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        m = sums / steps
        row = dict(epoch=epoch, loss=m[0], id_loss=m[1], train_acc=m[2], triplet=m[3], triplet_solved=m[4],
                   seconds=round(time.time() - start))
        msg = (f"epoch {epoch:3d}: loss {m[0]:.3f}  ID {m[1]:.3f} (train acc {m[2]:.0%})  triplet {m[3]:.3f} "
               f"({m[4]:.0%} solved)" + (f"  camera classifier {m[5]:.0%} (commonest {cam_chance:.0%})"
                                         if args.cam_adv > 0 else "") + f"  ({time.time() - t_epoch:.0f} s)")
        if args.train_all:
            if epoch == last_epoch:
                save_best(epoch)
        elif epoch % args.eval_every == 0 or epoch == args.epochs:
            rv = score(fps(val), val["pid"], val["cam"], grouping=False)
            row.update(val_rank1=rv["rank1"], val_mAP=rv["mAP"])
            msg += "\n   " + describe("val ", rv)
            if rv["mAP"] > best:
                best = rv["mAP"]
                save_best(epoch)
                msg += f"\n   new best validation mAP: {rv['mAP']:.1%} -> best_val.pt"
        print(msg)
        log.writerow(row)
        log_f.flush()
    log_f.close()

    # ---- final: best epoch on validation -> test, plain and re-ranked
    ck = torch.load(out / "best_val.pt", map_location=device)
    encoder.load_state_dict(ck["encoder"])
    bnneck.load_state_dict(ck["bnneck"])
    how = "all 625 people" if args.train_all else "chosen on validation people"
    print(f"\nFINAL ({start_kind} start, epoch {ck['epoch']}, {how}; scored on test):")
    ft = fps(test)
    np.save(out / "test_fingerprints.npy", ft)
    q, g = test["is_query"], ~test["is_query"]
    d = k_reciprocal_rerank(ft, q, g, k1=20, k2=6, lam=0.1)
    cmc, mAP = evaluate(d, test["pid"][q], test["pid"][g], test["cam"][q], test["cam"][g])
    cmc_x, mAP_x = evaluate(d, test["pid"][q], test["pid"][g], test["cam"][q], test["cam"][g], cross_camera_only=True)
    final = {"start": start_kind, "epoch": ck["epoch"], "test": full_report("supervised ViT-Tiny", ft, test),
             "test_reranked": dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]),
                                   mAP_cross=float(mAP_x))}
    print(f"  re-ranked (k1=20, lam=0.1): R1 {cmc[0]:.1%}  mAP {mAP:.1%} | cross-camera R1 {cmc_x[0]:.1%}  "
          f"mAP {mAP_x:.1%}")
    # test extras: all 32 stored frames per tracklet (full-resolution cache shrunk to 128x64), + mirrored
    hr = load_cache(args.root, "test", args.hr_cache)
    if not np.array_equal(hr["pid"], test["pid"]):
        raise RuntimeError("full-resolution test cache is in a different order")
    Ts = hr["frames_per_tracklet"]

    @torch.no_grad()
    def fps_all(flip):
        encoder.eval(), bnneck.eval()
        out_f = []
        for i in range(0, len(hr["pid"]), 64):
            j = min(len(hr["pid"]), i + 64)
            fr = torch.from_numpy(np.array(hr["frames"][i * Ts:j * Ts])).to(device).float() / 255
            x = normalise(F.interpolate(fr, size=(128, 64), mode="area"))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = search_fn(x).float()
                if flip:
                    f = f + search_fn(torch.flip(x, dims=[-1])).float()
            out_f.append(f.view(j - i, Ts, -1).mean(dim=1).cpu())
        encoder.train(), bnneck.train()
        return torch.cat(out_f).numpy()

    print(f"  Test-time extras (same model, all {Ts} stored frames per tracklet):")
    fa = fps_all(False)
    final["test_allframes"] = full_report(f"{Ts} frames", fa, test)
    faf = fps_all(True)
    np.save(out / "test_fingerprints_allframes_flip.npy", faf)
    final["test_allframes_flip"] = full_report(f"{Ts} frames + mirrored", faf, test)
    d = k_reciprocal_rerank(faf, q, g, k1=20, k2=6, lam=0.1)
    cmc, mAP = evaluate(d, test["pid"][q], test["pid"][g], test["cam"][q], test["cam"][g])
    final["test_allframes_flip_reranked"] = dict(rank1=float(cmc[0]), mAP=float(mAP))
    print(f"  {Ts} frames + mirrored, re-ranked: R1 {cmc[0]:.1%}  mAP {mAP:.1%}")
    print("  Reference: Temporal LeJEPA + labels, no extras (EXP-021)  R1 57.0% mAP 42.9%")
    print("  Reference: V-JEPA ViT-B, same tricks (all 625 people)      R1 80.5% mAP 70.3% | re-ranked 81.1% / 80.0%")
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}  (total {(time.time() - start) / 60:.0f} min)")


if __name__ == "__main__":
    main()
