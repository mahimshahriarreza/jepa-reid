"""
EXP-028: Temporal LeJEPA ADAPTATION of V-JEPA 2.1 (no labels), before supervised fine-tuning.

Idea: V-JEPA learned a general video world model from millions of clips. We continue training its top layers on
MARS with OUR objective -- Temporal LeJEPA -- so it adapts to surveillance footage of walking people, then
fine-tune with labels exactly as before (scripts/train_vjepa_finetune.py --init-encoder <this run>).

For each training tracklet, two neighbouring 16-frame clips:
    past   -> V-JEPA -> region tokens [8 time steps x 12 body regions] -> projector -> z_past   [96, 256]
    future -> V-JEPA -> region tokens                                  -> projector -> z_future [96, 256]
A small transformer predictor sees ONLY z_past and predicts z_future.
    loss = (1 - lam) * |prediction - z_future|^2 + lam * SIGReg        (LeJEPA: no teacher, no stop-gradient)
SIGReg keeps the embeddings spread out evenly (no collapse): on clip means and on a sample of tokens.

Past and future clips get DIFFERENT random augmentation (crop, colours, background swap). The future clip's
background and colour tint cannot be predicted from the past clip, so a good prediction has to come from the
person -- the camera-shortcut lesson of the project, built into the objective.

No labels are used. As a progress check only, each epoch scores the label-free readout (centre regions +
whitening) on the validation people; the last epoch is the result (last.pt), best_readout.pt is kept too.

Run from the project root (jepa-reid):
    python scripts/adapt_vjepa_temporal.py --name vjepa_tlejepa_adapt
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
from jepa_reid.data.mars import load_cache
from jepa_reid.eval.mars_eval import describe, score
from jepa_reid.eval.vjepa_report import centre_pooled, fit_whitening
from jepa_reid.losses import SIGReg
from jepa_reid.models.vjepa import CENTRE_REGIONS, CLIP_FRAMES, N_REGIONS, N_SLOTS, encode_regions, load_vjepa

T = CLIP_FRAMES


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--cache", default="cache_hr")
    p.add_argument("--size", default="base")
    p.add_argument("--train-blocks", type=int, default=8)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--B", type=int, default=16, help="tracklets per step (2 clips each)")
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-heads", type=float, default=5e-4, help="projector + predictor")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--pred-depth", type=int, default=2)
    p.add_argument("--min-rows", type=int, default=8, help="skip tracklets shorter than this (cache rows)")
    p.add_argument("--monitor-train", type=int, default=1000, help="training tracklets used to fit the whitening")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class TemporalAdapter(nn.Module):
    """Projector (V-JEPA tokens -> d) and predictor (past tokens -> future tokens)."""

    def __init__(self, D, d=256, n_tokens=N_SLOTS * N_REGIONS, depth=2, heads=8):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, 1024), nn.GELU(), nn.Linear(1024, d))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        self.query = nn.Parameter(torch.zeros(1, n_tokens, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.pred = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.query, std=0.02)

    def embed(self, regions):                       # [B, 8, 12, D] -> [B, 96, d]
        return self.proj(regions.flatten(1, 2))

    def predict(self, z_past):                      # [B, 96, d] -> [B, 96, d]
        B, n = z_past.shape[:2]
        x = torch.cat([z_past + self.pos, self.query.expand(B, -1, -1) + self.pos], dim=1)
        return self.out(self.pred(x)[:, n:])


def gather(cache, rows, key):
    uniq, inv = np.unique(rows.ravel(), return_inverse=True)
    return torch.from_numpy(np.array(cache[key][uniq])[inv]).view(len(rows), T, *cache[key].shape[1:])


def past_future_rows(start, n, rng):
    """Two neighbouring clips of T cache rows each: consecutive halves of a random window when the tracklet
    is long enough (2T rows = 2 x ~1.3 s), otherwise the tracklet's first and second half, spread evenly."""
    if n >= 2 * T:
        a = start + rng.integers(0, n - 2 * T + 1)
        return a + np.arange(T), a + T + np.arange(T)
    h = n // 2
    return (start + np.linspace(0, h - 1, T).round().astype(np.int64),
            start + h + np.linspace(0, n - h - 1, T).round().astype(np.int64))


@torch.no_grad()
def readout_check(encoder, val, train, mon_idx, device, chunk=32):
    """Label-free readout (centre regions + whitening fitted on training tracklets) scored on validation people."""
    def tokens(cache, idx_or_none, rows_fn):
        out = []
        n = len(cache["pid"]) if idx_or_none is None else len(idx_or_none)
        for i in range(0, n, chunk):
            frames = rows_fn(i, min(n, i + chunk)).to(device)
            out.append(encode_regions(encoder, plain_clips(frames)))
        return torch.cat(out)

    Ts = val["frames_per_tracklet"]
    sel = torch.from_numpy(np.linspace(0, Ts - 1, T).round().astype(np.int64))
    vt = tokens(val, None, lambda i, j: torch.from_numpy(np.array(val["frames"][i * Ts:j * Ts]))
                .view(j - i, Ts, *val["frames"].shape[1:])[:, sel])
    starts, lengths = train["start"][mon_idx], train["length"][mon_idx]
    tr_rows = np.stack([s + np.linspace(0, n - 1, T).round().astype(np.int64) for s, n in zip(starts, lengths)])
    tt = tokens(train, mon_idx, lambda i, j: gather(train, tr_rows[i:j], "frames"))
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

    train, val = load_cache(args.root, "train", args.cache), load_cache(args.root, "val", args.cache)
    pool = np.flatnonzero(train["length"] >= args.min_rows)          # all 625 training people, no labels used
    mon_idx = np.sort(np.random.default_rng(1).choice(len(train["pid"]), args.monitor_train, replace=False))
    print(f"{len(pool)} training tracklets (of {len(train['pid'])}; shorter than {args.min_rows} rows skipped), "
          f"no labels; {args.B} tracklets x 2 clips per step")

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
    adapter = TemporalAdapter(D, args.proj_dim, depth=args.pred_depth).to(device)
    sigreg = SIGReg().to(device)
    print(f"Adapting {sum(p.numel() for p in bb_params) / 1e6:.1f}M V-JEPA parameters (top {args.train_blocks} blocks); "
          f"projector + predictor {sum(p.numel() for p in adapter.parameters()) / 1e6:.1f}M")

    opt = torch.optim.AdamW([{"params": bb_params, "lr": args.lr_backbone},
                             {"params": adapter.parameters(), "lr": args.lr_heads}], weight_decay=args.wd)
    steps = len(pool) // args.B
    total, warm = args.epochs * steps, max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    def save(fname, epoch, rv):
        state = encoder.state_dict()
        torch.save({"encoder_trainable": {k: state[k] for k in trainable}, "adapter": adapter.state_dict(),
                    "args": vars(args), "epoch": epoch, "readout_val": rv}, out / fname)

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
        idx = rng.choice(pool, args.B, replace=False)
        past, fut = zip(*[past_future_rows(train["start"][i], train["length"][i], rng) for i in idx])
        rows = np.concatenate([np.stack(past), np.stack(fut)])               # [2B, T]: past clips, then future
        return gather(train, rows, "frames").pin_memory(), gather(train, rows, "masks").pin_memory()

    prefetch = ThreadPoolExecutor(max_workers=1)
    for epoch in range(1, args.epochs + 1):
        sums, t_epoch = np.zeros(4), time.time()
        nxt = prefetch.submit(load_batch)
        for step in range(steps):
            f_cpu, m_cpu = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch)
            with torch.no_grad():                   # independent augmentation for every clip, past and future
                clips = augment_clips(f_cpu.to(device, non_blocking=True), m_cpu.to(device, non_blocking=True))
            z = adapter.embed(encode_regions(encoder, clips))                 # [2B, 96, d]
            z_past, z_fut = z[:args.B], z[args.B:]
            pred = adapter.predict(z_past)
            prediction = (pred - z_fut).pow(2).mean()
            tok = z.flatten(0, 1)
            tok = tok[torch.randperm(len(tok), device=device)[:2048]]
            reg = 0.5 * (sigreg(z.mean(dim=1)) + sigreg(tok))
            loss = (1 - args.lam) * prediction + args.lam * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + list(adapter.parameters()), args.clip_grad)
            opt.step()
            sched.step()
            with torch.no_grad():
                copy = (z_past.detach() - z_fut.detach()).pow(2).mean()
            sums += [loss.item(), prediction.item(), copy.item(), reg.item()]
            if epoch == 1 and step == 19:
                per = (time.time() - t_epoch) / 20
                print(f"  first 20 steps: {per:.2f} s/step -> about {per * steps / 60:.0f} min per epoch, "
                      f"{per * steps * args.epochs / 60:.0f} min in total; peak GPU memory "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        m = sums / steps
        rv = readout_check(encoder, val, train, mon_idx, device)
        print(f"epoch {epoch:2d}: loss {m[0]:.3f}  prediction {m[1]:.3f} (copy the past {m[2]:.3f})  sigreg {m[3]:.2f}"
              f"  ({(time.time() - t_epoch) / 60:.1f} min)\n   " + describe("readout val", rv))
        log.writerow(dict(epoch=epoch, loss=m[0], prediction=m[1], copy_baseline=m[2], sigreg=m[3],
                          readout_val_rank1=rv["rank1"], readout_val_mAP=rv["mAP"], seconds=round(time.time() - start)))
        log_f.flush()
        save("last.pt", epoch, rv)
        if rv["mAP"] > best:
            best = rv["mAP"]
            save("best_readout.pt", epoch, rv)
    log_f.close()
    print(f"\nDone in {(time.time() - start) / 60:.0f} min. Adapted encoder: {out / 'last.pt'}")
    print("Next: fine-tune with labels from it, e.g.\n  python scripts/train_vjepa_finetune.py --name vjepa_ft8_hr_cam_all_tl "
          f"--cache cache_hr --train-blocks 8 --erase-p 0.5 --epochs 25 --cam-adv 0.3 --train-all "
          f"--init-encoder {out / 'last.pt'}")


if __name__ == "__main__":
    main()
