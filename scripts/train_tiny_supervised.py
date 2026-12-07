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

from jepa_reid.data.gpu_augment import augment_once, normalise, to_model_input
from jepa_reid.data.mars import fit_masks, load_cache, load_eval_cache, load_split, make_encoder
from jepa_reid.eval import evaluate
from jepa_reid.eval import camera_normalise
from jepa_reid.eval.mars_eval import describe, fingerprints, score, tracklet_fingerprints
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
    # ---- improvement experiments (Dec 2026); all off by default, so earlier commands behave exactly as before
    p.add_argument("--pool", default="mean", choices=["mean", "attn"],
                   help="E1 (EXP-047): how frames become one fingerprint. attn = a small layer scores every frame "
                        "and the frames are averaged with those weights (sharp, unblocked frames count more)")
    p.add_argument("--pos-other-cam", action="store_true",
                   help="E2 (EXP-048): the triplet's hardest positive must come from another camera "
                        "(falls back to any camera when the batch has none for that person)")
    p.add_argument("--neg-memory", type=int, default=0,
                   help="E3 (EXP-049): keep this many fingerprints from earlier batches as extra triplet negatives")
    p.add_argument("--distill", default="",
                   help="E4 (EXP-045): teacher fingerprints (.npz from extract_teacher_fingerprints.py); the student's "
                        "batch similarity matrix is pulled towards the teacher's")
    p.add_argument("--distill-weight", type=float, default=10.0)
    p.add_argument("--hr", action="store_true",
                   help="E9 (EXP-051): full-resolution 256x128 frames; the --init checkpoint must be a full-resolution one")
    # E8 (EXP-052): cross-camera pseudo-identities, NO identity labels. Every --recluster-every epochs the training
    # tracklets are fingerprinted, camera-normalised and clustered (k-reciprocal distance + DBSCAN); the clusters replace
    # the person labels for the ID loss and the triplet. True labels only print how clean the clusters are.
    p.add_argument("--pseudo", action="store_true", help="E8: train on clusters instead of person labels")
    p.add_argument("--recluster-every", type=int, default=5)
    p.add_argument("--eps", type=float, default=0.6, help="DBSCAN radius on the k-reciprocal (Jaccard) distance")
    p.add_argument("--min-samples", type=int, default=3, help="DBSCAN: tracklets needed to start a cluster")
    return p.parse_args()


def dbscan_precomputed(d, eps, min_samples):
    """DBSCAN on a distance matrix [N, N]: core items have >= min_samples items (themselves included) within eps;
    core items within eps of each other share a cluster; other items join their nearest core item within eps,
    or stay unclustered (-1)."""
    N = len(d)
    nb = d <= eps
    np.fill_diagonal(nb, True)
    core = nb.sum(axis=1) >= min_samples
    ci = np.flatnonzero(core)
    parent = np.arange(N)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    a, b = np.nonzero(np.triu(nb[np.ix_(ci, ci)], 1))
    for x, y in zip(ci[a], ci[b]):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
    lab, roots = -np.ones(N, dtype=np.int64), {}
    for i in ci:
        lab[i] = roots.setdefault(find(i), len(roots))
    for i in np.flatnonzero(~core):
        cand = ci[nb[i, ci]]
        if len(cand):
            lab[i] = lab[cand[np.argmin(d[i, cand])]]
    return lab


class AttnPool(nn.Module):
    """E1: per-frame score -> softmax over the frames of a clip -> weighted average. Starts as a plain mean
    (zero weights), so training begins exactly where the mean-pooled model does."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        nn.init.zeros_(self.score[1].weight), nn.init.zeros_(self.score[1].bias)

    def weights(self, per_frame):                         # [n, T, D] -> [n, T, 1]
        return torch.softmax(self.score(per_frame.float()).float(), dim=1)

    def forward(self, per_frame):
        return (self.weights(per_frame) * per_frame.float()).sum(dim=1)


def triplet_plus(f, labels, cams, margin, other_cam=False, mem_f=None, mem_y=None):
    """Batch-hard triplet with two options: positives from other cameras only (E2), and extra negatives from a
    memory of earlier batches' fingerprints (E3). With neither option it equals batch_hard_triplet."""
    f = F.normalize(f, dim=1)
    d = 1 - f @ f.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(f), dtype=torch.bool, device=f.device)
    pos = same & ~eye
    if other_cam:
        xcam = pos & (cams[:, None] != cams[None, :])
        has = xcam.any(dim=1, keepdim=True)
        pos = torch.where(has, xcam, pos)                 # no other-camera positive in the batch: any camera
    hardest_pos = d.masked_fill(~pos, -1.0).max(dim=1).values
    hardest_neg = d.masked_fill(same, 9.0).min(dim=1).values
    if mem_f is not None and len(mem_f):
        dm = 1 - f @ mem_f.T
        dm = dm.masked_fill(labels[:, None] == mem_y[None, :], 9.0)
        hardest_neg = torch.minimum(hardest_neg, dm.min(dim=1).values)
    return F.relu(hardest_pos - hardest_neg + margin).mean(), (hardest_pos < hardest_neg).float().mean()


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


def build_encoder(init, device, hr=False):
    if init.lower() == "none":
        print("Starting from RANDOM weights (control run)")
        return make_encoder("tiny", hr).to(device), "random"
    ckpt = torch.load(init, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    if bool(a.get("hr", False)) != hr:
        raise RuntimeError(f"{init} was trained {'with' if a.get('hr') else 'without'} --hr; use the same setting here")
    encoder = make_encoder(a.get("model", "tiny"), hr)
    if "encoder" in ckpt:                                # a label-stage checkpoint (e.g. the E8 pseudo-identity run)
        weights = ckpt["encoder"]
    else:                                                # a Temporal LeJEPA checkpoint
        weights = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    if not weights:
        raise RuntimeError(f"{init} holds no encoder weights -- is it a Temporal LeJEPA checkpoint?")
    encoder.load_state_dict(weights)                     # strict: every encoder weight must be there
    print(f"Starting from {init} (epoch {ckpt.get('epoch')}): the encoder only; projector, predictor and heads dropped")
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
    train, split = load_cache(args.root, "train", "cache_hr" if args.hr else "cache"), load_split(args.root)
    val, test = load_eval_cache(args.root, "val", args.hr), load_eval_cache(args.root, "test", args.hr)
    H, W = (256, 128) if args.hr else (128, 64)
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
    encoder, start_kind = build_encoder(args.init, device, args.hr)
    bnneck = nn.BatchNorm1d(encoder.dim).to(device)
    bnneck.bias.requires_grad_(False)                    # standard BNNeck: no shift
    classifier = nn.Linear(encoder.dim, C, bias=False).to(device)
    nn.init.normal_(classifier.weight, std=0.001)
    cam_clf = nn.Sequential(nn.Linear(encoder.dim, 256), nn.ReLU(), nn.Linear(256, len(cam_ids))).to(device)
    pool = AttnPool(encoder.dim).to(device) if args.pool == "attn" else None
    mods = (encoder, bnneck, classifier) + ((cam_clf,) if args.cam_adv > 0 else ()) + ((pool,) if pool else ())
    teacher = None
    if args.distill:
        z = np.load(args.distill)
        if not (np.array_equal(z["pid"], train["pid"]) and np.array_equal(z["start"], train["start"])):
            raise RuntimeError(f"{args.distill} is not in the same tracklet order as the training cache")
        teacher = torch.from_numpy(z["fp"]).to(device)
        print(f"E4 distillation: teacher {args.distill} ({teacher.shape[1]}-d), weight {args.distill_weight}")
    if args.pool == "attn":
        print("E1 attention pooling over frames")
    if args.pos_other_cam:
        print("E2 triplet positives from other cameras only")
    if args.neg_memory:
        print(f"E3 memory of the last {args.neg_memory} fingerprints as extra negatives")
    mem_f = mem_y = None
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

    @torch.no_grad()
    def pooled_fps(frames_mm, n, T=16, chunk=128):
        """Like mars_eval.fingerprints, but frames are averaged with the attention weights (E1)."""
        out_f = []
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            x = torch.from_numpy(np.array(frames_mm[i * T:j * T])).to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                e = encoder(to_model_input(x))
            e = e.float().view(j - i, T, -1)
            w = pool.weights(e)
            out_f.append((w * bnneck(e.flatten(0, 1)).view(j - i, T, -1)).sum(dim=1).cpu())
        return torch.cat(out_f).numpy()

    def fps(cache):
        encoder.eval(), bnneck.eval()
        if pool is not None:
            pool.eval()
            f = pooled_fps(cache["frames"], len(cache["pid"]))
            pool.train()
        else:
            f = fingerprints(search_fn, cache["frames"], len(cache["pid"]))
        encoder.train(), bnneck.train()
        return f

    def load_batch():
        people = rng.choice(C, args.P, replace=C < args.P)   # (E8 can have fewer clusters than P early on)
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
        return f, m, torch.from_numpy(label[idx]), torch.from_numpy(cam_label[idx]), torch.from_numpy(tidx[idx])

    log_f = open(out / "log.csv", "w", newline="")
    cols = ["epoch", "loss", "id_loss", "train_acc", "triplet", "triplet_solved", "val_rank1", "val_mAP", "seconds"]
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()

    def save_best(epoch):
        torch.save({"encoder": encoder.state_dict(), "bnneck": bnneck.state_dict(), "args": vars(args),
                    "pool": pool.state_dict() if pool is not None else None, "epoch": epoch}, out / "best_val.pt")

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
    true_label = label.copy()
    for epoch in range(1, last_epoch + 1):
        if args.pseudo and (epoch - 1) % args.recluster_every == 0:     # E8: new pseudo-identities
            t_c = time.time()
            encoder.eval(), bnneck.eval()
            fb = tracklet_fingerprints(search_fn, train, tidx)
            encoder.train(), bnneck.train()
            dist = k_reciprocal_rerank(camera_normalise(fb, train["cam"][tidx]), np.arange(len(tidx)),
                                       np.arange(len(tidx)), k1=20, k2=6, lam=0.0)
            pl = dbscan_precomputed(dist, args.eps, args.min_samples)
            del dist
            label, C = pl, int(pl.max()) + 1
            by_class = [np.nonzero(pl == c)[0] for c in range(C)]
            # how clean are the clusters? (true labels used ONLY for this printout)
            inc = pl >= 0
            purity = sum(np.bincount(true_label[by_class[c]]).max() for c in range(C)) / max(1, inc.sum())
            ncam = np.mean([len(np.unique(cam_label[m])) for m in by_class])
            print(f"   pseudo-identities (epoch {epoch}): {C} clusters from {inc.sum()}/{len(pl)} tracklets "
                  f"(true people: {len(np.unique(true_label))}); purity {purity:.0%}; {ncam:.1f} cameras per cluster "
                  f"({time.time() - t_c:.0f} s)")
            # new classifier: one row per cluster, started at the cluster's average fingerprint
            cent = torch.stack([torch.from_numpy(fb[m]).float().mean(0) for m in by_class]).to(device)
            new_clf = nn.Linear(encoder.dim, C, bias=False).to(device)
            with torch.no_grad():
                new_clf.weight.copy_(F.normalize(cent, dim=1))
            for g in opt.param_groups:
                g["params"] = [new_clf.weight if p is classifier.weight else p for p in g["params"]]
            opt.state.pop(classifier.weight, None)
            params = [new_clf.weight if p is classifier.weight else p for p in params]
            classifier = new_clf
        sums, t_epoch = np.zeros(6), time.time()
        nxt = prefetch.submit(load_batch)
        for step in range(steps):
            f_cpu, m_cpu, y, ycam, tix = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch)
            frames = f_cpu.to(device, non_blocking=True)
            masks = fit_masks(m_cpu.to(device, non_blocking=True), frames)
            y, ycam = y.to(device), ycam.to(device)
            x = augment_once(frames, tuple(args.scale), masks, out_size=(H, W), **aug)   # [B * frames, 3, H, W]
            if args.erase_p > 0:
                x = random_erase(x, args.erase_p)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                per_frame = encoder(x)
            pf = per_frame.float().view(B, args.frames, -1)
            feat = pool(pf) if pool is not None else pf.mean(dim=1)                      # clip fingerprint
            logits = classifier(bnneck(feat))
            id_loss = F.cross_entropy(logits, y, label_smoothing=args.smooth)
            tf = centre_for_triplet(feat, ycam, args.triplet_center)
            if args.pos_other_cam or args.neg_memory:
                tri, solved = triplet_plus(tf, y, ycam, args.margin, other_cam=args.pos_other_cam,
                                           mem_f=mem_f, mem_y=mem_y)
            else:
                tri, solved = batch_hard_triplet(tf, y, args.margin)
            loss = id_loss + tri
            if args.neg_memory:                          # E3: remember this batch for the next steps
                nf, ny = F.normalize(feat.detach(), dim=1), y.detach()
                mem_f = nf if mem_f is None else torch.cat([nf, mem_f])[:args.neg_memory]
                mem_y = ny if mem_y is None else torch.cat([ny, mem_y])[:args.neg_memory]
            if teacher is not None:                      # E4: match the teacher's view of who looks like whom
                fs = F.normalize(feat, dim=1)
                ft = F.normalize(teacher[tix.to(device)], dim=1)
                loss = loss + args.distill_weight * (fs @ fs.T - ft @ ft.T).pow(2).mean()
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
    if pool is not None:
        pool.load_state_dict(ck["pool"])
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
            x = normalise(fr if args.hr else F.interpolate(fr, size=(128, 64), mode="area"))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                views = [x, torch.flip(x, dims=[-1])] if flip else [x]
                f = 0
                for v in views:
                    if pool is None:
                        f = f + search_fn(v).float().view(j - i, Ts, -1).mean(dim=1)
                    else:
                        e = encoder(v).float().view(j - i, Ts, -1)
                        f = f + (pool.weights(e) * bnneck(e.flatten(0, 1)).view(j - i, Ts, -1)).sum(dim=1)
            out_f.append(f.cpu())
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
