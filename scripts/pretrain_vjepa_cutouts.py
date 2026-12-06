"""
Label-free pretraining of V-JEPA 2.1 on person CUT-OUTS from web videos (no labels of any kind).

Supervisor's idea: show the world model lots of walking people with NO background, so the only thing left to
learn about is the person. Our earlier label-free attempts all failed the same way -- the model kept
background/camera information because it is easy to predict -- and cut-outs remove exactly that.

Training task, in the style V-JEPA itself was trained (hide parts of a clip, predict them in embedding space):
    cut-out clip (16 frames, person on flat neutral grey; random crop + flip)
      target : the full clip            -> V-JEPA -> 8 time steps x 12 body regions -> projector -> z      [96, 256]
      context: same clip, a few blocks
               hidden in EVERY frame    -> V-JEPA -> ...                             -> projector -> z_ctx  [96, 256]
    A small transformer predictor sees z_ctx and predicts z at the hidden regions.
    loss = (1 - lam) * prediction error on hidden regions + lam * SIGReg     (LeJEPA: no teacher, no stop-gradient)
Blocks are hidden in every frame ("tubes"), so a hidden part cannot simply be copied from a neighbouring frame:
it has to be inferred from the rest of the person (and from how that person looks over time).

Progress check only (no training signal): after every epoch, the label-free readout of the MARS validation people
(centre regions + whitening fitted on MARS training clips). Saves last.pt and best_readout.pt; both can be passed to
train_vjepa_finetune.py --init-encoder for the usual label training.

Run from the project root (jepa-reid):
    python scripts/pretrain_vjepa_cutouts.py --name vjepa_cutout_pretrain --grad-checkpoint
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

from jepa_reid.data.clip_augment import augment_clips, plain_clips
from jepa_reid.data.ilidsvid import MEAN
from jepa_reid.data.mars import load_cache
from jepa_reid.eval.mars_eval import describe, score
from jepa_reid.eval.vjepa_report import centre_pooled, fit_whitening
from jepa_reid.losses import SIGReg
from jepa_reid.models.vjepa import (CENTRE_REGIONS, CLIP_FRAMES, N_REGIONS, N_SLOTS, REGION_COLS, REGION_ROWS,
                                    TOKEN_GRID, encode_regions, load_vjepa)

T = CLIP_FRAMES
_, GH, GW = TOKEN_GRID          # 16 x 8 patch grid per time step


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--web", default="web_cutouts", help="cut-out cache inside data/mars/cache_hr")
    p.add_argument("--min-sharp", type=float, default=18.0, help="skip pieces blurrier than this (about the blurriest 10%%)")
    p.add_argument("--size", default="base")
    p.add_argument("--train-blocks", type=int, default=8)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=300, help="steps per epoch (clips are sampled at random)")
    p.add_argument("--B", type=int, default=16, help="clips per step (each passes V-JEPA twice: context + target)")
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-heads", type=float, default=5e-4, help="projector + predictor")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--pred-depth", type=int, default=2)
    p.add_argument("--blocks", type=int, default=4, help="hidden blocks per clip")
    p.add_argument("--block-scale", type=float, nargs=2, default=(0.15, 0.3), help="area of each block")
    p.add_argument("--hide", type=float, nargs=2, default=(0.3, 0.7), help="allowed total hidden fraction")
    p.add_argument("--monitor-train", type=int, default=1000, help="MARS training clips used to fit the whitening")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class MaskedPredictor(nn.Module):
    """Projector (V-JEPA region tokens -> d) and predictor (context tokens -> all 96 positions)."""

    def __init__(self, D, d=256, n_tokens=N_SLOTS * N_REGIONS, depth=2, heads=8):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Linear(1024, d))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.query = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.hidden_flag = nn.Parameter(torch.zeros(1, 1, d))   # tells the predictor which context tokens were hidden
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.pred = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        for t in (self.pos, self.query, self.hidden_flag):
            nn.init.trunc_normal_(t, std=0.02)

    def embed(self, regions):                        # [B, 8, 12, D] -> [B, 96, d]
        return self.proj(regions.flatten(1, 2))

    def predict(self, z_ctx, hidden):                # z_ctx [B, 96, d], hidden bool [B, 96] -> [B, 96, d]
        B, n = z_ctx.shape[:2]
        ctx = z_ctx + self.pos + hidden.unsqueeze(-1).float() * self.hidden_flag
        x = torch.cat([ctx, self.query.expand(B, -1, -1) + self.pos], dim=1)
        return self.out(self.pred(x)[:, n:])


def tube_masks(B, n_blocks, scale, hide, rng):
    """Random blocks on the 16 x 8 patch grid, the same in every frame. Returns bool [B, 16, 8] (True = hidden)."""
    out = np.zeros((B, GH, GW), bool)
    for b in range(B):
        for _ in range(20):                          # resample until the total hidden area is in range
            m = np.zeros((GH, GW), bool)
            for _ in range(n_blocks):
                area = rng.uniform(*scale) * GH * GW
                r = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))      # height / width
                h = int(np.clip(round(math.sqrt(area * r)), 1, GH))
                w = int(np.clip(round(math.sqrt(area / r)), 1, GW))
                y, x = rng.integers(0, GH - h + 1), rng.integers(0, GW - w + 1)
                m[y:y + h, x:x + w] = True
            if hide[0] <= m.mean() <= hide[1]:
                break
        out[b] = m
    return out


def hidden_regions(patch_mask):
    """bool [B, 16, 8] -> bool [B, 96]: region (row band x column group) at least half hidden, for all 8 time steps."""
    pm = torch.as_tensor(patch_mask, dtype=torch.float32)
    rows = pm.view(len(pm), REGION_ROWS, GH // REGION_ROWS, GW).mean(dim=2)            # [B, 4, 8]
    frac = torch.stack([rows[:, :, a:b].mean(dim=2) for a, b in REGION_COLS], dim=2)    # [B, 4, 3]
    hid = frac.flatten(1) >= 0.5                                                        # [B, 12]
    none = ~hid.any(dim=1)                                                              # always hide something
    hid[none, frac.flatten(1)[none].argmax(dim=1)] = True
    return hid[:, None, :].expand(-1, N_SLOTS, -1).flatten(1)                          # [B, 96]


def gather(cache, rows, key):
    uniq, inv = np.unique(rows.ravel(), return_inverse=True)
    return torch.from_numpy(np.array(cache[key][uniq])[inv]).view(len(rows), T, *cache[key].shape[1:])


def cutout(frames_u8, masks_u8):
    """Person on flat neutral grey (the normalisation mean, i.e. exactly 0 after normalising). uint8 in and out."""
    x = frames_u8.float() / 255.0                                            # [B, T, 3, 256, 128]
    m = masks_u8.float() / 255.0                                             # [B, T, 1, 128, 64]
    B, Tt = m.shape[:2]
    m = F.interpolate(m.flatten(0, 1), size=x.shape[-2:], mode="bilinear", align_corners=False).view(B, Tt, 1, *x.shape[-2:])
    grey = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    return ((x * m + grey * (1 - m)) * 255).round().to(torch.uint8)


@torch.no_grad()
def readout_check(encoder, val, train, mon_idx, device, chunk=32):
    """Label-free readout (centre regions + whitening fitted on MARS training clips) scored on MARS validation people."""
    def tokens(n, rows_fn):
        out = []
        for i in range(0, n, chunk):
            out.append(encode_regions(encoder, plain_clips(rows_fn(i, min(n, i + chunk)).to(device))))
        return torch.cat(out)

    Ts = val["frames_per_tracklet"]
    sel = torch.from_numpy(np.linspace(0, Ts - 1, T).round().astype(np.int64))
    vt = tokens(len(val["pid"]), lambda i, j: torch.from_numpy(np.array(val["frames"][i * Ts:j * Ts]))
                .view(j - i, Ts, *val["frames"].shape[1:])[:, sel])
    starts, lengths = train["start"][mon_idx], train["length"][mon_idx]
    tr_rows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64) for s, n in zip(starts, lengths)])
    tt = tokens(len(mon_idx), lambda i, j: gather(train, tr_rows[i:j], "frames"))
    mu, w = fit_whitening(centre_pooled(tt, CENTRE_REGIONS), 256)
    f = ((centre_pooled(vt, CENTRE_REGIONS) - mu) @ w).cpu().numpy()
    return score(f, val["pid"], val["cam"], grouping=False)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    web = load_cache(args.root, args.web, "cache_hr")
    pool = np.flatnonzero((web["length"] >= T) & (web["sharp"] >= args.min_sharp))
    print(f"Web cut-outs: {len(pool)} pieces used of {len(web['start'])} (blur score >= {args.min_sharp}), "
          f"{int(web['length'][pool].sum())} frames, no labels; {args.B} clips x 2 passes per step")
    train, val = load_cache(args.root, "train", "cache_hr"), load_cache(args.root, "val", "cache_hr")
    mon_idx = np.sort(np.random.default_rng(1).choice(len(train["pid"]), args.monitor_train, replace=False))

    encoder = load_vjepa(args.size, device)
    blocks = encoder.blocks
    for blk in blocks[-args.train_blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for name, p in encoder.named_parameters():
        if name.split(".")[0].startswith("norm"):
            p.requires_grad_(True)
    if args.grad_checkpoint:
        from torch.utils.checkpoint import checkpoint

        def wrap(fwd):
            def run(*a, **k):
                return checkpoint(fwd, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else fwd(*a, **k)
            return run
        for blk in blocks[-args.train_blocks:]:
            blk.forward = wrap(blk.forward)
    trainable = [n for n, p in encoder.named_parameters() if p.requires_grad]
    bb_params = [p for p in encoder.parameters() if p.requires_grad]
    D = getattr(encoder, "embed_dim", None) or {"base": 768, "large": 1024}[args.size]
    head = MaskedPredictor(D, args.proj_dim, depth=args.pred_depth).to(device)
    sigreg = SIGReg().to(device)
    print(f"Training {sum(p.numel() for p in bb_params) / 1e6:.1f}M V-JEPA parameters (top {args.train_blocks} blocks); "
          f"projector + predictor {sum(p.numel() for p in head.parameters()) / 1e6:.1f}M")

    opt = torch.optim.AdamW([{"params": bb_params, "lr": args.lr_backbone},
                             {"params": head.parameters(), "lr": args.lr_heads}], weight_decay=args.wd)
    total, warm = args.epochs * args.steps, max(1, int(args.warmup * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    def save(fname, epoch, rv):
        state = encoder.state_dict()
        torch.save({"encoder_trainable": {k: state[k] for k in trainable}, "predictor": head.state_dict(),
                    "args": vars(args), "epoch": epoch,
                    "readout_val": {"rank1": float(rv["rank1"]), "mAP": float(rv["mAP"])}}, out / fname)

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=["epoch", "loss", "prediction", "copy_baseline", "sigreg",
                                            "readout_val_rank1", "readout_val_mAP", "seconds"])
    log.writeheader()
    start = time.time()
    encoder.eval()
    rv = readout_check(encoder, val, train, mon_idx, device)
    print("epoch  0 (original V-JEPA)\n   " + describe("readout val", rv))
    log.writerow(dict(epoch=0, readout_val_rank1=rv["rank1"], readout_val_mAP=rv["mAP"], seconds=0))
    best = rv["mAP"]

    def load_batch():
        idx = rng.choice(pool, args.B, replace=len(pool) < args.B)
        rows = np.stack([web["start"][i] + rng.integers(0, web["length"][i] - T + 1) + np.arange(T) for i in idx])
        pm = tube_masks(args.B, args.blocks, args.block_scale, args.hide, rng)
        return gather(web, rows, "frames").pin_memory(), gather(web, rows, "masks").pin_memory(), pm

    prefetch = ThreadPoolExecutor(max_workers=1)
    for epoch in range(1, args.epochs + 1):
        sums, t_epoch = np.zeros(4), time.time()
        nxt = prefetch.submit(load_batch)
        for step in range(args.steps):
            f_cpu, m_cpu, pm = nxt.result()
            if step + 1 < args.steps:
                nxt = prefetch.submit(load_batch)
            with torch.no_grad():
                cut = cutout(f_cpu.to(device, non_blocking=True), m_cpu.to(device, non_blocking=True))
                # crop + flip only (no colour changes, no background: there is none left)
                target_clip = augment_clips(cut, None, jitter_p=0.0, grey_p=0.0, channel_gain=0.0, bg_swap_p=0.0)
                pix = torch.as_tensor(pm, device=device).repeat_interleave(16, 1).repeat_interleave(16, 2)  # [B, 256, 128]
                context_clip = target_clip * (~pix).view(args.B, 1, 1, *pix.shape[1:])    # hidden = 0 = neutral grey
                hidden = hidden_regions(pm).to(device)                                     # [B, 96]
            z = head.embed(encode_regions(encoder, torch.cat([target_clip, context_clip])))  # [2B, 96, d]
            z_tgt, z_ctx = z[:args.B], z[args.B:]
            pred = head.predict(z_ctx, hidden)
            err = (pred - z_tgt).pow(2).mean(dim=-1)                                        # [B, 96]
            prediction = err[hidden].mean()
            tok = z.flatten(0, 1)
            tok = tok[torch.randperm(len(tok), device=device)[:2048]]
            reg = 0.5 * (sigreg(z_tgt.mean(dim=1)) + sigreg(tok))
            loss = (1 - args.lam) * prediction + args.lam * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + list(head.parameters()), args.clip_grad)
            opt.step()
            sched.step()
            with torch.no_grad():                    # lazy guess: the context token at the same place
                copy = (z_ctx.detach() - z_tgt.detach()).pow(2).mean(dim=-1)[hidden].mean()
            sums += [loss.item(), prediction.item(), copy.item(), reg.item()]
            if epoch == 1 and step == 19:
                per = (time.time() - t_epoch) / 20
                print(f"  first 20 steps: {per:.2f} s/step -> about {per * args.steps / 60:.0f} min per epoch, "
                      f"{per * total / 60:.0f} min in total (plus readout checks); peak GPU memory "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        m = sums / args.steps
        rv = readout_check(encoder, val, train, mon_idx, device)
        print(f"epoch {epoch:2d}: loss {m[0]:.3f}  prediction {m[1]:.3f} (lazy guess {m[2]:.3f})  sigreg {m[3]:.2f}"
              f"  ({(time.time() - t_epoch) / 60:.1f} min)\n   " + describe("readout val", rv))
        log.writerow(dict(epoch=epoch, loss=m[0], prediction=m[1], copy_baseline=m[2], sigreg=m[3],
                          readout_val_rank1=rv["rank1"], readout_val_mAP=rv["mAP"], seconds=round(time.time() - start)))
        log_f.flush()
        save("last.pt", epoch, rv)
        if rv["mAP"] > best:
            best = rv["mAP"]
            save("best_readout.pt", epoch, rv)
    log_f.close()
    print(f"\nDone in {(time.time() - start) / 60:.0f} min. Saved {out / 'last.pt'}"
          + (f" and {out / 'best_readout.pt'}" if (out / "best_readout.pt").exists() else " (readout never beat the original)"))


if __name__ == "__main__":
    main()
