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

Optional --web <cache>: also train on unlabelled web person CUT-OUTS (scripts/build_web_cutouts.py), still with
no labels. Web clips replace part of each step's MARS clips (in proportion to how much data each has), so steps,
images per step and epochs stay exactly as before: any change comes from the data, not from more training. Web
clips are cut-outs (person on flat neutral grey, no background swap); MARS clips keep their usual recipe.

--recipe v2 (lessons from the V-JEPA cut-out work and LUPerson, Fu et al. CVPR 2021):
  * keep clothing colour: no brightness/contrast/saturation jitter, greyscale only 5% (was 40%); the white-balance
    style channel gain stays (it mimics camera tint without turning one clothing colour into another)
  * strong random erasing on the PAST frames only (50% of frames, 2-60% of the image), like LUPerson's pretraining
  * web cut-outs: each frame's outline is grown/shrunk a little and the empty area is filled with grey, a random flat
    colour or smooth noise, so "web clip on flat grey" and the exact outline stop being easy clues

Run from the project root (jepa-reid):
    python scripts/train_temporal_mars.py --name mars_temporal_tiny
    python scripts/train_temporal_mars.py --name mars_temporal_tiny_web --web web_cutouts
    python scripts/train_temporal_mars.py --name mars_temporal_tiny_web_v2 --web web_cutouts --recipe v2
    python scripts/train_temporal_mars.py --name mars_temporal_tiny_lup_v2 --web web_cutouts,web_lup --recipe v2

Several cut-out caches can be given at once (comma-separated); they are used as one pool. With a big pool, the
share of web clips per step is capped (--web-max-frac, default half), so MARS -- the data we are tested on -- still
makes up at least half of every step.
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

from jepa_reid.data.gpu_augment import augment_once
from jepa_reid.data.ilidsvid import MEAN
from jepa_reid.data.mars import CombinedRows, fit_masks, load_cache, load_eval_cache, load_split, make_encoder, train_frame_rows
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
    p.add_argument("--web", default="", help="unlabelled web cut-out cache(s) in <root>/cache_hr, comma-separated "
                                             "(e.g. web_cutouts or web_cutouts,web_lup)")
    p.add_argument("--web-max-frac", type=float, default=0.5,
                   help="at most this share of each step's clips are web clips (the rest stay MARS)")
    p.add_argument("--min-sharp", type=float, default=18.0, help="skip web pieces blurrier than this")
    p.add_argument("--recipe", default="v1", choices=["v1", "v2"], help="v2: keep colour, strong erasing, varied cut-out fill")
    # EXP-042 (E5): agreement across time. Every frame of a clip must also agree with the mean of the clip's past frames
    # (LeJEPA's view agreement, with the views taken from different moments), mixed with future prediction.
    p.add_argument("--xframe-weight", type=float, default=0.0,
                   help="share of cross-frame agreement in the main loss (0 = prediction only, as before)")
    # EXP-043 (E6): camera-adversarial loss during pretraining. Camera numbers come with the footage (no identity labels):
    # a small classifier guesses each MARS clip's camera through a gradient-reversal layer, so the encoder learns to hide it.
    p.add_argument("--cam-adv", type=float, default=0.0, help="weight of the camera-adversarial loss (0 = off)")
    # E7 (EXP-050): also predict the future frames' body parts (horizontal bands of patch tokens, head to feet)
    p.add_argument("--part-pred", type=int, default=0, help="number of horizontal body bands to predict (0 = off)")
    p.add_argument("--part-weight", type=float, default=0.5, help="weight of the part-prediction loss")
    # E9 (EXP-051): full resolution. 256x128 frames with 16x16 patches (same 128 tokens as 128x64 with 8x8 patches)
    p.add_argument("--hr", action="store_true", help="train and evaluate on the full-resolution 256x128 frames")
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less GPU memory, ~30%% slower)")
    p.add_argument("--resume", action="store_true",
                   help="continue an interrupted run (same --name and settings) from its last finished epoch")
    return p.parse_args()


def load_web(root, names):
    """One or more cut-out caches as one: frames/masks are chained row arrays, starts are shifted."""
    caches = [load_cache(root, n.strip(), "cache_hr") for n in names.split(",") if n.strip()]
    web = dict(caches[0])
    for c in caches[1:]:
        off = len(web["frames"])
        web["start"] = np.r_[web["start"], c["start"] + off]
        for k in ("length", "sharp"):
            web[k] = np.r_[web[k], c[k]]
        web["frames"] = CombinedRows(web["frames"], c["frames"])
        web["masks"] = CombinedRows(web["masks"], c["masks"])
    return web, [len(c["start"]) for c in caches]


class GradReverse(torch.autograd.Function):
    """Identity going forward; gradient times -alpha going backward (the camera classifier learns to find the
    camera, the encoder below it learns to hide it)."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def clip_starts(cache, pids, window):
    """First cache row of every possible window of `window` consecutive frames, within one tracklet."""
    keep = np.isin(cache["pid"], pids) & (cache["length"] >= window)
    return np.concatenate([np.arange(s, s + n - window + 1)
                           for s, n in zip(cache["start"][keep], cache["length"][keep])])


def web_cutout_small(frames_u8, masks_u8, size=None):
    """Web frames [N, 3, 256, 128] + masks [N, 1, 128, 64] (uint8, on GPU) -> cut-outs on flat grey at `size`
    (default the masks' 128x64), uint8."""
    size = size or tuple(masks_u8.shape[-2:])
    x = F.interpolate(frames_u8.float() / 255.0, size=size, mode="area")
    m = F.interpolate(masks_u8.float() / 255.0, size=size, mode="bilinear", align_corners=False)
    grey = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    return ((x * m + grey * (1 - m)) * 255).round().to(torch.uint8)


def web_cutout_v2(frames_u8, masks_u8, max_edge=2, size=None):
    """Web frames [N, 3, 256, 128] + masks [N, 1, 128, 64] -> 128x64 cut-outs, per frame: outline grown/shrunk by up
    to max_edge pixels, empty area filled with grey (40%), a random flat colour (30%) or smooth noise (30%). uint8."""
    size = size or tuple(masks_u8.shape[-2:])
    x = F.interpolate(frames_u8.float() / 255.0, size=size, mode="area")
    m = F.interpolate(masks_u8.float() / 255.0, size=size, mode="bilinear", align_corners=False)
    if size != tuple(masks_u8.shape[-2:]):
        max_edge *= size[0] // masks_u8.shape[-2]          # same outline change, measured in 128x64 pixels
    N, dev = len(x), x.device
    k = torch.randint(-max_edge, max_edge + 1, (N,), device=dev)
    grown = F.max_pool2d(m, 2 * max_edge + 1, stride=1, padding=max_edge)
    shrunk = -F.max_pool2d(-m, 2 * max_edge + 1, stride=1, padding=max_edge)
    m = torch.where((k > 0).view(N, 1, 1, 1), grown, torch.where((k < 0).view(N, 1, 1, 1), shrunk, m))
    grey = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1).expand(N, 3, *x.shape[-2:])
    flat = torch.rand(N, 3, 1, 1, device=dev).expand_as(grey)
    noise = F.interpolate(torch.rand(N, 3, 8, 4, device=dev), size=x.shape[-2:], mode="bilinear", align_corners=False)
    u = torch.rand(N, 1, 1, 1, device=dev)
    bg = torch.where(u < 0.4, grey, torch.where(u < 0.7, flat, noise))
    return ((x * m + bg * (1 - m)) * 255).round().to(torch.uint8)


def random_erase(x, p=0.5, area=(0.02, 0.6)):
    """Strong random erasing on normalised images [N, 3, H, W]: one rectangle of noise per image with chance p."""
    N, _, Hh, Ww = x.shape
    x = x.clone()
    for i in torch.nonzero(torch.rand(N) < p).flatten().tolist():
        a = np.random.uniform(*area) * Hh * Ww
        r = math.exp(np.random.uniform(math.log(0.3), math.log(3.3)))
        h, w = int(round(math.sqrt(a * r))), int(round(math.sqrt(a / r)))
        if 0 < h < Hh and 0 < w < Ww:
            y0, x0 = np.random.randint(0, Hh - h), np.random.randint(0, Ww - w)
            x[i, :, y0:y0 + h, x0:x0 + w] = torch.randn(3, h, w, device=x.device)
    return x


def evaluate_all(encoder, val, test, with_test=True):
    encoder.eval()
    rv = score(fingerprints(encoder, val["frames"], len(val["pid"])), val["pid"], val["cam"], grouping=False)
    if not with_test:                    # full resolution: the test set is 18 GB of frames, so it is scored at the end
        encoder.train()
        return rv, None, None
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
    train = load_cache(args.root, "train", "cache_hr" if args.hr else "cache")   # hr: masks still come from 128x64
    val, test = load_eval_cache(args.root, "val", args.hr), load_eval_cache(args.root, "test", args.hr)
    H, W = (256, 128) if args.hr else (128, 64)
    if args.hr:
        print("E9 full resolution: 256x128 frames, 16x16 patches")
    split = load_split(args.root)
    window = args.n_ctx + args.n_tgt
    starts = clip_starts(train, split["train_pids"], window)
    usable = (np.isin(train["pid"], split["train_pids"]) & (train["length"] >= window)).sum()
    total_tr = np.isin(train["pid"], split["train_pids"]).sum()
    # Same number of steps per epoch as the baseline (same compute, fair comparison)
    steps = len(train_frame_rows(train, split["train_pids"])) // args.baseline_batch
    full_steps = steps
    if args.max_steps:
        steps = min(steps, args.max_steps)
    use_masks = args.bg_swap_p > 0
    web, web_starts, n_web = None, None, 0
    if args.web:
        web, per_cache = load_web(args.root, args.web)
        ok = (web["length"] >= window) & (web["sharp"] >= args.min_sharp)
        web_starts = np.concatenate([np.arange(s, s + n - window + 1) for s, n in zip(web["start"][ok], web["length"][ok])])
        prop = args.clips * len(web_starts) / (len(web_starts) + len(starts))      # share by amount of data
        n_web = int(round(min(prop, args.clips * args.web_max_frac)))
        print(f"Web cut-outs (no labels) from {args.web} ({' + '.join(map(str, per_cache))} pieces): {ok.sum()} pieces "
              f"after the blur filter, {len(web_starts)} possible clips -> {n_web} of the {args.clips} clips per step "
              f"are web cut-outs (by amount of data it would be {prop:.0f}; cap {args.web_max_frac:.0%}), "
              f"{args.clips - n_web} MARS")
    n_mars = args.clips - n_web
    # camera of every cache row (MARS clips only; web cut-outs have no MARS camera)
    cam_ids = np.unique(train["cam"])
    row_cam = np.zeros(len(train["frames"]), dtype=np.int64)
    for s0, n0, c0 in zip(train["start"], train["length"], train["cam"]):
        row_cam[s0:s0 + n0] = np.searchsorted(cam_ids, c0)
    print(f"{len(starts)} possible clips of {window} frames from {usable}/{total_tr} training tracklets "
          f"(shorter ones skipped); {args.clips} clips x {window} frames = {args.clips * window} images/step; "
          f"{steps} steps/epoch")

    def rows_of(cache, clip_start, key):
        rows = clip_start[:, None] + np.arange(window)              # [clips, window]
        uniq, inv = np.unique(rows.ravel(), return_inverse=True)     # read each row once, in file order
        return torch.from_numpy(np.asarray(cache[key][uniq])[inv]).pin_memory()

    def load_batch(_=None):
        cs = rng.choice(starts, n_mars)
        f = rows_of(train, cs, "frames")
        m = rows_of(train, cs, "masks") if use_masks else None
        cams = torch.from_numpy(row_cam[cs])
        if not n_web:
            return f, m, None, None, cams
        ws = rng.choice(web_starts, n_web)
        return f, m, rows_of(web, ws, "frames"), rows_of(web, ws, "masks"), cams

    # ---- model
    encoder = make_encoder(args.model, args.hr).to(device)
    encoder.grad_ckpt = args.grad_ckpt
    model = TemporalLeJEPA(encoder, args.n_ctx, args.n_tgt, pred_depth=args.pred_depth, n_parts=args.part_pred).to(device)
    print(f"{args.model} encoder, {sum(p.numel() for p in encoder.parameters()) / 1e6:.1f}M parameters")
    if args.part_pred:
        print(f"E7 body-part prediction: {args.part_pred} horizontal bands per frame, weight {args.part_weight}")
    sigreg = SIGReg().to(device)
    cam_clf = nn.Sequential(nn.Linear(encoder.dim, 256), nn.ReLU(), nn.Linear(256, len(cam_ids))).to(device)
    params = list(model.parameters()) + (list(cam_clf.parameters()) if args.cam_adv > 0 else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    if args.xframe_weight > 0:
        print(f"EXP-042 agreement across time: main loss = {1 - args.xframe_weight:.2f} x prediction + "
              f"{args.xframe_weight:.2f} x cross-frame agreement")
    if args.cam_adv > 0:
        print(f"EXP-043 camera loss during pretraining: weight {args.cam_adv}, {len(cam_ids)} cameras, MARS clips only")
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    cols = ["epoch", "loss", "prediction", "copy_baseline", "sigreg", "xframe", "cam_acc", "parts", "lr",
            "val_rank1", "val_mAP", "val_rank1_camnorm", "val_mAP_camnorm",
            "test_rank1", "test_rank5", "test_mAP", "test_rank1_camnorm", "test_rank5_camnorm", "test_mAP_camnorm",
            "test_nn_same_cam", "test_nn_same_cam_camnorm", "nn_same_cam_chance", "eff_rank", "seconds"]
    best = {"": -1.0, "_camnorm": -1.0}
    first_epoch = 1
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        if "opt" not in ck:
            raise RuntimeError("last.pt was saved before --resume existed; this run has to start over")
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        cam_clf.load_state_dict(ck["cam_clf"])
        best, first_epoch = ck["best"], ck["epoch"] + 1
        print(f"RESUMING {args.name} after epoch {ck['epoch']} (best validation mAP so far {best['']:.1%})")
    elif args.resume:
        print("--resume: no last.pt yet, starting from the beginning")
    resuming = first_epoch > 1
    log_f = open(out / "log.csv", "a" if resuming else "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=cols)
    if not resuming:
        log.writeheader()

    def do_eval(epoch, row):
        rv, rt, er = evaluate_all(encoder, val, test, with_test=not args.hr)
        row.update({f"val_{k}": rv[k] for k in ("rank1", "mAP", "rank1_camnorm", "mAP_camnorm")})
        print("   " + describe("val ", rv))
        if rt is not None:
            row.update({f"test_{k}": rt[k] for k in ("rank1", "rank5", "mAP", "rank1_camnorm", "rank5_camnorm",
                                                     "mAP_camnorm", "nn_same_cam", "nn_same_cam_camnorm")})
            row.update(nn_same_cam_chance=rt["nn_same_cam_chance"], eff_rank=er)
            print("   " + describe("test", rt) + f"  eff.rank {er:.0f}")
        for suffix, fname in (("", "best_val.pt"), ("_camnorm", "best_val_camnorm.pt")):
            if rv["mAP" + suffix] > best[suffix]:
                best[suffix] = rv["mAP" + suffix]
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / fname)
                print(f"   new best validation mAP{suffix or ' (as is)'}: {rv['mAP' + suffix]:.1%} -> {fname}")

    if not resuming:
        print("epoch 0 (untrained):")
        row = {"epoch": 0, "seconds": 0}
        do_eval(0, row)
        log.writerow(row)

    aug = dict(bg_swap_p=args.bg_swap_p, grey_p=args.grey_p, channel_gain=args.channel_gain, centre=args.centre)
    v2 = args.recipe == "v2"
    if v2:
        aug.update(grey_p=0.05, jitter_strength=0.0)
        print("Recipe v2: no brightness/contrast/saturation jitter, greyscale 5%, strong erasing on past frames, "
              "varied cut-out outline and fill")
    start = time.time()
    prefetch = ThreadPoolExecutor(max_workers=1)
    for epoch in range(first_epoch, args.epochs + 1):
        sums = torch.zeros(7, device=device)
        nxt = prefetch.submit(load_batch)
        for step in range(steps):
            f_cpu, m_cpu, wf_cpu, wm_cpu, cams_cpu = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch)
            frames = f_cpu.to(device, non_blocking=True).view(n_mars, window, *f_cpu.shape[1:])
            masks = fit_masks(m_cpu.to(device, non_blocking=True), f_cpu).view(n_mars, window, 1, *frames.shape[-2:]) \
                if use_masks else None
            c, t = args.n_ctx, args.n_tgt
            ctx = augment_once(frames[:, :c].flatten(0, 1), tuple(args.global_scale),
                               masks[:, :c].flatten(0, 1) if use_masks else None, out_size=(H, W), **aug).view(n_mars, c, 3, H, W)
            tgt = augment_once(frames[:, c:].flatten(0, 1), tuple(args.local_scale),
                               masks[:, c:].flatten(0, 1) if use_masks else None, out_size=(H, W), **aug).view(n_mars, t, 3, H, W)
            if n_web:                                   # cut-outs: no background to swap
                cut = web_cutout_v2 if v2 else web_cutout_small
                wf = cut(wf_cpu.to(device, non_blocking=True), wm_cpu.to(device, non_blocking=True), size=(H, W))
                wf = wf.view(n_web, window, *wf.shape[1:])
                waug = dict(aug, bg_swap_p=0.0, out_size=(H, W))
                wctx = augment_once(wf[:, :c].flatten(0, 1), tuple(args.global_scale), None, **waug).view(n_web, c, 3, H, W)
                wtgt = augment_once(wf[:, c:].flatten(0, 1), tuple(args.local_scale), None, **waug).view(n_web, t, 3, H, W)
                ctx, tgt = torch.cat([ctx, wctx]), torch.cat([tgt, wtgt])
            if v2:                                       # strong erasing on the past frames only
                ctx = random_erase(ctx.flatten(0, 1)).view_as(ctx)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if args.part_pred:
                    z_ctx, z_tgt, pred, emb, zp_ctx, zp_tgt, pred_p = model.forward_parts(ctx, tgt)
                else:
                    z_ctx, z_tgt, pred, emb = model(ctx, tgt, return_emb=True)
            loss, prd, reg, copy = temporal_loss(z_ctx, z_tgt, pred, sigreg, args.lam)
            xfr = cam_acc = prt = torch.zeros((), device=device)
            if args.part_pred:                           # E7: predict the future frames' body bands too
                prt = (pred_p.float() - zp_tgt.float()).pow(2).mean()
                preg = sigreg(torch.cat([zp_ctx, zp_tgt], dim=1).flatten(0, 1).float())
                loss = loss + args.part_weight * ((1 - args.lam) * prt + args.lam * preg)
            if args.xframe_weight > 0:                   # E5: every frame agrees with the mean of the past frames
                zc, zt = z_ctx.float(), z_tgt.float()
                centre = zc.mean(dim=1, keepdim=True)
                xfr = (torch.cat([zc, zt], dim=1) - centre).pow(2).mean()
                w = args.xframe_weight
                loss = (1 - args.lam) * ((1 - w) * prd + w * xfr) + args.lam * reg
            if args.cam_adv > 0:                         # E6: hide the camera (MARS clips are the first n_mars)
                prog = ((epoch - 1) * steps + step) / total
                alpha = 2.0 / (1.0 + math.exp(-10.0 * prog)) - 1.0
                clip_emb = emb[:n_mars].float().mean(dim=1)
                ycam = cams_cpu.to(device, non_blocking=True)
                cam_logits = cam_clf(GradReverse.apply(clip_emb, alpha))
                loss = loss + args.cam_adv * F.cross_entropy(cam_logits, ycam)
                cam_acc = (cam_logits.argmax(dim=1) == ycam).float().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sums += torch.stack([loss.detach(), prd.detach(), copy, reg.detach(), xfr.detach(), cam_acc.detach(),
                                 prt.detach()])
            if epoch == first_epoch and step == 19:
                torch.cuda.synchronize()
                per = (time.time() - start) / 20
                print(f"  first 20 steps: {per:.2f} s/step -> a full epoch ({full_steps} steps) about {per * full_steps / 60:.0f} "
                      f"min, {args.epochs} full epochs about {per * full_steps * args.epochs / 3600:.1f} h (plus evaluation); "
                      f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            if step % 500 == 0 and step:
                print(f"  epoch {epoch} step {step}/{steps} ({time.time() - start:.0f} s)")

        loss_m, prd_m, copy_m, reg_m, xfr_m, cacc_m, prt_m = (sums / steps).tolist()
        row = {"epoch": epoch, "loss": loss_m, "prediction": prd_m, "copy_baseline": copy_m, "sigreg": reg_m,
               "xframe": xfr_m, "cam_acc": cacc_m, "parts": prt_m,
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - start)}
        print(f"epoch {epoch:3d}: loss {loss_m:.4f}  prediction {prd_m:.4f} (copy-the-past {copy_m:.4f})  "
              f"sigreg {reg_m:.3f}" + (f"  cross-frame {xfr_m:.4f}" if args.xframe_weight > 0 else "")
              + (f"  camera classifier {cacc_m:.0%}" if args.cam_adv > 0 else "")
              + (f"  parts {prt_m:.4f}" if args.part_pred else "")
              + f"  lr {row['lr']:.1e}  ({row['seconds']} s)")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            do_eval(epoch, row)
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "cam_clf": cam_clf.state_dict(), "best": best}, out / "last.pt")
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
