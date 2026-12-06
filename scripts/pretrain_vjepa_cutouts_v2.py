"""
Label-free V-JEPA pretraining on web person cut-outs, version 2: built to block the silhouette shortcut.

What went wrong in version 1 (pretrain_vjepa_cutouts.py): context and target were the SAME clip with holes, the
targets were per-region tokens, and V-JEPA produced its own targets. With the background gone, the outline of the
person carried over perfectly from context to target, so V-JEPA learned to describe shape and layout and its
identity information halved (label-free readout 45 -> 25 on normal crops AND on cut-outs).

The fixes, and where each comes from:
  1. TWO VIEWS, NOT ONE CLIP WITH HOLES (LeJEPA / JEPA multi-view prediction). The context and the target are two
     different 16-frame windows of the same tracked person (often from different pieces of the same track, i.e.
     seconds apart), each with its OWN random crop, zoom and flip. Outline position, size and pose no longer carry
     over; the person's appearance does.
  2. SAME COLOURS IN BOTH VIEWS, NO COLOUR JITTER (LUPerson, Fu et al. CVPR 2021: colour jitter hurts re-ID
     pretraining because re-ID relies on clothing colour). Our own MARS adaptation had used different colours per
     view and lost colour information.
  3. PART-LEVEL SUMMARY TARGETS (PASS, Zhu et al. ECCV 2022: part-level targets keep fine detail that one global
     target loses). The target is 4 body-part embeddings (head/shoulders, torso, hips, legs), each averaged over the
     whole clip and over left/centre/right: no time step and no horizontal layout left to predict.
  4. A FIXED TEACHER FOR THE TARGETS (V-JEPA/I-JEPA use a separate target encoder; MaskDistill/Img2Vec use a frozen
     pretrained one). The targets come from the ORIGINAL, frozen V-JEPA. The student can no longer make its own
     targets easy, and the targets carry V-JEPA's full appearance knowledge. Targets are layer-normalised (data2vec).
  5. BREAK THE OUTLINE AS A CLUE. In each view, independently: the mask edge is randomly grown or shrunk a little,
     and the empty area is filled with neutral grey, a random flat colour or smooth random noise. Still no real
     background (the supervisor's cut-out idea), but the exact outline and the grey edge stop being reliable.
  6. HIDE MORE OF THE CONTEXT (V-JEPA hides 75-90%; LuPerson found strong erasing helps pretraining): blocks hidden
     in every frame cover 40-75% of the context view (version 1: 30-70%).
  7. OPTIONAL, OUR OWN IDEA: SILHOUETTE-ADVERSARIAL LOSS (--shape-adv W). Exactly like the camera loss that helped
     the label stage: a small head tries to draw the person's coarse outline (16 x 8) from the student's embedding,
     and gradient reversal makes V-JEPA hide it. Off by default, so its effect can be measured separately.
  LeJEPA's SIGReg stays on the student's clip embedding (lam 0.05).

Progress check after every epoch (label-free, MARS validation people): the readout on normal crops AND on
cut-outs. Version 1 fell 45 -> 25 on both; if the fixes work, the cut-out readout should hold or rise.
Needs outputs/diag/val_masks.npy (made by diagnose_cutout_readout.py, already done).

Run from the project root (jepa-reid):
    python scripts/pretrain_vjepa_cutouts_v2.py --name vjepa_cutout_v2 --grad-checkpoint
    python scripts/pretrain_vjepa_cutouts_v2.py --name vjepa_cutout_v2_shape --grad-checkpoint --shape-adv 0.1
"""

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_reid.data.clip_augment import plain_clips
from jepa_reid.data.ilidsvid import MEAN, STD
from jepa_reid.data.mars import load_cache
from jepa_reid.eval.mars_eval import describe, score
from jepa_reid.eval.vjepa_report import centre_pooled, fit_whitening
from jepa_reid.losses import SIGReg
from jepa_reid.models.vjepa import CENTRE_REGIONS, CLIP_FRAMES, REGION_ROWS, TOKEN_GRID, encode_regions, load_vjepa

T = CLIP_FRAMES
_, GH, GW = TOKEN_GRID              # 16 x 8 patch grid
H, W = 256, 128


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--web", default="web_cutouts")
    p.add_argument("--min-sharp", type=float, default=18.0)
    p.add_argument("--size", default="base")
    p.add_argument("--train-blocks", type=int, default=8)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--B", type=int, default=32, help="clip pairs per step")
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-heads", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.05, help="SIGReg weight")
    p.add_argument("--pred-dim", type=int, default=384)
    p.add_argument("--pred-depth", type=int, default=2)
    p.add_argument("--scale", type=float, nargs=2, default=(0.6, 1.0), help="crop area of each view")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--block-scale", type=float, nargs=2, default=(0.15, 0.35))
    p.add_argument("--hide", type=float, nargs=2, default=(0.4, 0.75))
    p.add_argument("--edge", type=int, default=3, help="largest mask grow/shrink, in pixels (x2 at 256x128)")
    p.add_argument("--shape-adv", type=float, default=0.0, help="silhouette-adversarial weight (0 = off)")
    p.add_argument("--monitor-train", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ----------------------------------------------------------------------------- views
def morph(m, k):
    """Grow (k > 0) or shrink (k < 0) a soft mask [N, 1, h, w] by |k| pixels."""
    if k == 0:
        return m
    r = 2 * abs(k) + 1
    if k > 0:
        return F.max_pool2d(m, r, stride=1, padding=abs(k))
    return -F.max_pool2d(-m, r, stride=1, padding=abs(k))


def make_view(frames_u8, masks_u8, args, gen_edge):
    """
    One augmented cut-out view, the same for all 16 frames of a clip.
    frames [B, T, 3, 256, 128] uint8, masks [B, T, 1, 128, 64] uint8 (GPU) ->
    normalised clip [B, 3, T, 256, 128] and the transformed person mask [B, T, 1, 256, 128].
    """
    B, Tt = frames_u8.shape[:2]
    dev = frames_u8.device
    x = frames_u8.float() / 255.0
    m = F.interpolate(masks_u8.float().flatten(0, 1) / 255.0, size=(H, W), mode="bilinear", align_corners=False)
    # 5a. grow / shrink the outline a little, per clip
    ks = gen_edge.integers(-args.edge, args.edge + 1, size=B) * 2          # pixels at 256 x 128
    m = m.view(B, Tt, 1, H, W)
    m = torch.stack([morph(m[b], int(k)) for b, k in enumerate(ks)])
    # 1. own crop + zoom + flip per view (frames and mask together)
    area = torch.empty(B, device=dev).uniform_(*args.scale)
    r = torch.empty(B, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)).exp()
    w = (area * r).sqrt().clamp(max=1.0)
    h = (area / r).sqrt().clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w) * 0.5
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h) * 0.5
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    theta = theta.repeat_interleave(Tt, dim=0)
    grid = F.affine_grid(theta, (B * Tt, 3, H, W), align_corners=False)
    x = F.grid_sample(x.flatten(0, 1), grid, mode="bilinear", padding_mode="zeros", align_corners=False).view(B, Tt, 3, H, W)
    m = F.grid_sample(m.flatten(0, 1), grid, mode="bilinear", padding_mode="zeros", align_corners=False).view(B, Tt, 1, H, W)
    # 5b. fill everything outside the person: grey (40%), a flat colour (30%) or smooth noise (30%), per clip
    mean = torch.tensor(MEAN, device=dev).view(1, 1, 3, 1, 1)
    flat = torch.rand(B, 1, 3, 1, 1, device=dev)
    noise = F.interpolate(torch.rand(B, 3, 8, 4, device=dev), size=(H, W), mode="bilinear", align_corners=False).unsqueeze(1)
    u = torch.rand(B, 1, 1, 1, 1, device=dev)
    bg = torch.where(u < 0.4, mean.expand(B, 1, 3, H, W), torch.where(u < 0.7, flat.expand(B, 1, 3, H, W), noise))
    x = x * m + bg * (1 - m)
    # 2. no colour jitter (LUPerson); normalise
    x = (x - mean) / torch.tensor(STD, device=dev).view(1, 1, 3, 1, 1)
    return x.permute(0, 2, 1, 3, 4).contiguous(), m


def tube_masks(B, n_blocks, scale, hide, rng):
    """Random blocks on the 16 x 8 patch grid, the same in every frame. bool [B, 16, 8], True = hidden."""
    out = np.zeros((B, GH, GW), bool)
    for b in range(B):
        for _ in range(20):
            m = np.zeros((GH, GW), bool)
            for _ in range(n_blocks):
                area = rng.uniform(*scale) * GH * GW
                rr = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
                hh = int(np.clip(round(math.sqrt(area * rr)), 1, GH))
                ww = int(np.clip(round(math.sqrt(area / rr)), 1, GW))
                y, x = rng.integers(0, GH - hh + 1), rng.integers(0, GW - ww + 1)
                m[y:y + hh, x:x + ww] = True
            if hide[0] <= m.mean() <= hide[1]:
                break
        out[b] = m
    return out


# ----------------------------------------------------------------------------- heads
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


class PartPredictor(nn.Module):
    """Student region tokens of the context view [B, 8, 12, D] -> 4 body-part embeddings of the target view [B, 4, D]."""

    def __init__(self, D, d=384, depth=2, heads=8, n_tokens=96, n_parts=REGION_ROWS):
        super().__init__()
        self.inp = nn.Linear(D, d)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.hidden_flag = nn.Parameter(torch.zeros(1, 1, d))
        self.queries = nn.Parameter(torch.zeros(1, n_parts, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, D))
        for t in (self.pos, self.hidden_flag, self.queries):
            nn.init.trunc_normal_(t, std=0.02)

    def forward(self, regions, hidden):
        B = len(regions)
        x = self.inp(regions.flatten(1, 2)) + self.pos + hidden.unsqueeze(-1).float() * self.hidden_flag
        x = torch.cat([x, self.queries.expand(B, -1, -1)], dim=1)
        return self.out(self.blocks(x)[:, -self.queries.shape[1]:])


def part_targets(regions):
    """Teacher region tokens [B, 8 time steps, 12 regions, D] -> 4 part embeddings [B, 4, D], layer-normalised."""
    B, t, _, D = regions.shape
    parts = regions.view(B, t, REGION_ROWS, 3, D).mean(dim=(1, 3))
    return F.layer_norm(parts, (D,))


def hidden_regions(patch_mask):
    """bool [B, 16, 8] -> bool [B, 96]: regions (4 row bands x 3 column groups) at least half hidden, all time steps."""
    from jepa_reid.models.vjepa import N_SLOTS, REGION_COLS
    pm = torch.as_tensor(patch_mask, dtype=torch.float32)
    rows = pm.view(len(pm), REGION_ROWS, GH // REGION_ROWS, GW).mean(dim=2)
    frac = torch.stack([rows[:, :, a:b].mean(dim=2) for a, b in REGION_COLS], dim=2)
    hid = frac.flatten(1) >= 0.5
    return hid[:, None, :].expand(-1, N_SLOTS, -1).flatten(1)


# ----------------------------------------------------------------------------- progress check
def cutout_u8(frames_u8, masks_u8):
    x = frames_u8.float() / 255
    B, Tt = masks_u8.shape[:2]
    m = F.interpolate(masks_u8.float().flatten(0, 1) / 255, size=x.shape[-2:], mode="bilinear",
                      align_corners=False).view(B, Tt, 1, *x.shape[-2:])
    grey = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    return ((x * m + grey * (1 - m)) * 255).round().to(torch.uint8)


@torch.no_grad()
def readouts(encoder, mon, val, device, chunk=32):
    """Label-free readout on MARS validation people: normal crops and cut-outs."""
    res = {}
    for cut in (False, True):
        def tokens(F_, M_):
            out = []
            for i in range(0, len(F_), chunk):
                f = torch.from_numpy(F_[i:i + chunk]).to(device)
                if cut:
                    f = cutout_u8(f, torch.from_numpy(M_[i:i + chunk]).to(device))
                out.append(encode_regions(encoder, plain_clips(f)))
            return torch.cat(out)
        mu, w = fit_whitening(centre_pooled(tokens(mon["f"], mon["m"]), CENTRE_REGIONS), 256)
        f = ((centre_pooled(tokens(mon["vf"], mon["vm"]), CENTRE_REGIONS) - mu) @ w).cpu().numpy()
        res["cut" if cut else "normal"] = score(f, val["pid"], val["cam"], grouping=False)
    return res


def gather(cache, rows, key):
    uniq, inv = np.unique(rows.ravel(), return_inverse=True)
    return torch.from_numpy(np.array(cache[key][uniq])[inv]).view(len(rows), T, *cache[key].shape[1:])


# ----------------------------------------------------------------------------- main
def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- web cut-outs: pieces of the same track give views seconds apart
    web = load_cache(args.root, args.web, "cache_hr")
    pool = np.flatnonzero((web["length"] >= T) & (web["sharp"] >= args.min_sharp))
    by_track = defaultdict(list)
    for i in pool:
        by_track[int(web["pid"][i])].append(i)
    multi = sum(len(v) > 1 for v in by_track.values())
    print(f"Web cut-outs: {len(pool)} pieces from {len(by_track)} tracks ({multi} tracks have 2+ pieces); no labels")

    # ---- progress-check data (MARS validation people, label-free readout)
    train, val = load_cache(args.root, "train", "cache_hr"), load_cache(args.root, "val", "cache_hr")
    Ts = val["frames_per_tracklet"]
    sel = np.linspace(0, Ts - 1, T).round().astype(np.int64)
    vrows = (np.arange(len(val["pid"]))[:, None] * Ts + sel[None]).ravel()
    vm_path = Path("outputs/diag/val_masks.npy")
    if not vm_path.exists():
        raise SystemExit(f"{vm_path} missing: run scripts/diagnose_cutout_readout.py once first")
    mon_idx = np.sort(np.random.default_rng(1).choice(len(train["pid"]), args.monitor_train, replace=False))
    trows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64)
                      for s, n in zip(train["start"][mon_idx], train["length"][mon_idx])]).ravel()
    mon = {"vf": np.asarray(val["frames"][vrows]).reshape(len(val["pid"]), T, 3, H, W), "vm": np.load(vm_path),
           "f": np.asarray(train["frames"][trows]).reshape(len(mon_idx), T, 3, H, W),
           "m": np.asarray(train["masks"][trows]).reshape(len(mon_idx), T, 1, 128, 64)}

    # ---- student (trained) and teacher (original V-JEPA, frozen)
    student = load_vjepa(args.size, device)
    teacher = load_vjepa(args.size, device)
    blocks = student.blocks
    for blk in blocks[-args.train_blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for n, p in student.named_parameters():
        if n.split(".")[0].startswith("norm"):
            p.requires_grad_(True)
    if args.grad_checkpoint:
        from torch.utils.checkpoint import checkpoint

        def wrap(fwd):
            def run(*a, **k):
                return checkpoint(fwd, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else fwd(*a, **k)
            return run
        for blk in blocks[-args.train_blocks:]:
            blk.forward = wrap(blk.forward)
    trainable = [n for n, p in student.named_parameters() if p.requires_grad]
    bb_params = [p for p in student.parameters() if p.requires_grad]
    D = getattr(student, "embed_dim", None) or {"base": 768, "large": 1024}[args.size]
    predictor = PartPredictor(D, args.pred_dim, args.pred_depth).to(device)
    proj = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Linear(1024, 256)).to(device)     # for SIGReg only
    heads = list(predictor.parameters()) + list(proj.parameters())
    shape_head = None
    if args.shape_adv > 0:
        shape_head = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, GH * GW)).to(device)
        heads += list(shape_head.parameters())
    sigreg = SIGReg().to(device)
    print(f"Training {sum(p.numel() for p in bb_params) / 1e6:.1f}M V-JEPA parameters (top {args.train_blocks} blocks); "
          f"targets from the frozen original V-JEPA; silhouette-adversarial "
          f"{'weight ' + str(args.shape_adv) if shape_head is not None else 'off'}")

    opt = torch.optim.AdamW([{"params": bb_params, "lr": args.lr_backbone},
                             {"params": heads, "lr": args.lr_heads}], weight_decay=args.wd)
    total, warm = args.epochs * args.steps, max(1, int(args.warmup * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    def save(fname, epoch, r):
        state = student.state_dict()
        torch.save({"encoder_trainable": {k: state[k] for k in trainable}, "args": vars(args), "epoch": epoch,
                    "readout_val": {k: {"rank1": float(v["rank1"]), "mAP": float(v["mAP"])} for k, v in r.items()}},
                   out / fname)

    cols = ["epoch", "loss", "prediction", "average_person_guess", "sigreg", "shape", "shape_baseline",
            "normal_rank1", "normal_mAP", "cut_rank1", "cut_mAP", "seconds"]
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()
    start = time.time()
    student.eval()
    teacher.eval()
    r = readouts(student, mon, val, device)
    print("epoch  0 (original V-JEPA)\n   " + describe("readout normal ", r["normal"]) + "\n   " + describe("readout cut-out", r["cut"]))
    log.writerow(dict(epoch=0, normal_rank1=r["normal"]["rank1"], normal_mAP=r["normal"]["mAP"],
                      cut_rank1=r["cut"]["rank1"], cut_mAP=r["cut"]["mAP"], seconds=0))

    def load_batch():
        a = rng.choice(pool, args.B)
        b = np.array([rng.choice(by_track[int(web["pid"][i])]) for i in a])           # same track, maybe another piece
        ra = np.stack([web["start"][i] + rng.integers(0, web["length"][i] - T + 1) + np.arange(T) for i in a])
        rb = np.stack([web["start"][i] + rng.integers(0, web["length"][i] - T + 1) + np.arange(T) for i in b])
        pm = tube_masks(args.B, args.blocks, args.block_scale, args.hide, rng)
        return [gather(web, ra, "frames").pin_memory(), gather(web, ra, "masks").pin_memory(),
                gather(web, rb, "frames").pin_memory(), gather(web, rb, "masks").pin_memory(), pm]

    edge_rng = np.random.default_rng(args.seed + 7)
    prefetch = ThreadPoolExecutor(max_workers=1)
    step_all = 0
    for epoch in range(1, args.epochs + 1):
        sums, t_epoch = np.zeros(6), time.time()
        nxt = prefetch.submit(load_batch)
        for step in range(args.steps):
            fa, ma, fb, mb, pm = nxt.result()
            if step + 1 < args.steps:
                nxt = prefetch.submit(load_batch)
            with torch.no_grad():
                ctx, mask_a = make_view(fa.to(device, non_blocking=True), ma.to(device, non_blocking=True), args, edge_rng)
                tgt, _ = make_view(fb.to(device, non_blocking=True), mb.to(device, non_blocking=True), args, edge_rng)
                pix = torch.as_tensor(pm, device=device).repeat_interleave(16, 1).repeat_interleave(16, 2)
                ctx = ctx * (~pix).view(args.B, 1, 1, H, W)                      # hidden blocks = neutral (0)
                hidden = hidden_regions(pm).to(device)
                target = part_targets(encode_regions(teacher, tgt))              # [B, 4, D], fixed teacher
                coarse = F.adaptive_avg_pool2d(mask_a.mean(dim=1), (GH, GW)).flatten(1)   # [B, 128] outline of view A
            s = encode_regions(student, ctx)                                     # [B, 8, 12, D]
            pred = predictor(s, hidden)
            prediction = F.mse_loss(pred, target)
            clip_emb = s.mean(dim=(1, 2))
            reg = sigreg(proj(clip_emb))
            loss = (1 - args.lam) * prediction + args.lam * reg
            shape_l = torch.zeros((), device=device)
            if shape_head is not None:
                prog = step_all / total
                alpha = 2.0 / (1.0 + math.exp(-10 * prog)) - 1.0
                logits = shape_head(GradReverse.apply(clip_emb, alpha))
                shape_l = F.binary_cross_entropy_with_logits(logits, coarse)
                loss = loss + args.shape_adv * shape_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + heads, args.clip_grad)
            opt.step()
            sched.step()
            step_all += 1
            with torch.no_grad():
                avg_guess = (target - target.mean(dim=0, keepdim=True)).pow(2).mean()
                c = coarse.mean(dim=0, keepdim=True).clamp(1e-4, 1 - 1e-4).expand_as(coarse)
                shape_base = F.binary_cross_entropy(c, coarse)
            sums += [loss.item(), prediction.item(), avg_guess.item(), reg.item(), shape_l.item(), shape_base.item()]
            if epoch == 1 and step == 19:
                per = (time.time() - t_epoch) / 20
                print(f"  first 20 steps: {per:.2f} s/step -> about {per * args.steps / 60:.0f} min per epoch, "
                      f"{per * total / 60:.0f} min in total (plus checks); peak GPU memory "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        m = sums / args.steps
        r = readouts(student, mon, val, device)
        shape_txt = f"  silhouette head {m[4]:.3f} (guess-the-average {m[5]:.3f})" if shape_head is not None else ""
        print(f"epoch {epoch:2d}: loss {m[0]:.3f}  prediction {m[1]:.3f} (guess-the-average-person {m[2]:.3f})  "
              f"sigreg {m[3]:.2f}{shape_txt}  ({(time.time() - t_epoch) / 60:.1f} min)\n   "
              + describe("readout normal ", r["normal"]) + "\n   " + describe("readout cut-out", r["cut"]))
        log.writerow(dict(epoch=epoch, loss=m[0], prediction=m[1], average_person_guess=m[2], sigreg=m[3], shape=m[4],
                          shape_baseline=m[5], normal_rank1=r["normal"]["rank1"], normal_mAP=r["normal"]["mAP"],
                          cut_rank1=r["cut"]["rank1"], cut_mAP=r["cut"]["mAP"], seconds=round(time.time() - start)))
        log_f.flush()
        save("last.pt", epoch, r)
    log_f.close()
    print(f"\nDone in {(time.time() - start) / 60:.0f} min. Saved {out / 'last.pt'} (use it with "
          f"train_vjepa_finetune.py --init-encoder)")


if __name__ == "__main__":
    main()
