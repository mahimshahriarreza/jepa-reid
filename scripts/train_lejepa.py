"""
Train the LeJEPA baseline (image version) on iLIDS-VID training people,
and evaluate on the test people of the same split.

Run from the project root (jepa-reid):
    python scripts/train_lejepa.py --name lejepa_tiny_s0

Everything lives on the GPU: all frames (uint8, ~1 GB), augmentation, model.
Outputs in outputs/runs/<name>/: config.json, log.csv, checkpoint_epXXX.pt (one per evaluation)
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from jepa_reid.data import load_split
from jepa_reid.data.frame_cache import frames_of_clips, load_frame_cache, select_clips
from jepa_reid.data.gpu_augment import make_views
from jepa_reid.eval import camera_normalise, cosine_distance, evaluate
from jepa_reid.eval.features import effective_rank, fingerprints_from_cache
from jepa_reid.losses import SIGReg
from jepa_reid.models import vit_small, vit_tiny
from jepa_reid.models.lejepa import LeJEPA, lejepa_loss


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="run name, used for the output folder")
    p.add_argument("--root", default="data/ilids-vid")
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--model", default="tiny", choices=["tiny", "small"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128, help="frames per step (each gets n_global+n_local views)")
    p.add_argument("--n-global", type=int, default=2)
    p.add_argument("--n-local", type=int, default=4)
    p.add_argument("--lam", type=float, default=0.05, help="SIGReg weight lambda (the one LeJEPA hyperparameter)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=10, help="warm-up epochs")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    # Colour augmentation (EXP-A). Defaults = the original baseline settings.
    p.add_argument("--grey-p", type=float, default=0.2, help="chance a view is made greyscale")
    p.add_argument("--channel-gain", type=float, default=0.0,
                   help="per-channel R/G/B gain range +-g (camera tint simulation); 0 = off")
    # Crop settings (defaults = the original baseline settings)
    p.add_argument("--local-scale", type=float, nargs=2, default=[0.1, 0.4],
                   help="area share range for local (small) crops")
    p.add_argument("--bg-swap-p", type=float, default=0.0,
                   help="chance each view gets a new background (EXP-B; needs data/<root>/masks_cache.pt); 0 = off")
    p.add_argument("--centre", type=float, default=1.0,
                   help="how far crop centres may wander from the middle (1 = anywhere, 0.5 = middle half)")
    return p.parse_args()


@torch.no_grad()
def run_eval(encoder, frames, cache, test_clips):
    """Fingerprint = mean of the 16 evenly spaced frame summaries. Query cam1, gallery cam2."""
    encoder.eval()
    feats = fingerprints_from_cache(encoder, frames, cache, test_clips)
    encoder.train()
    pid = cache["pid"][test_clips].numpy()
    cam = cache["cam"][test_clips].numpy()
    q, g = cam == 0, cam == 1
    f = feats.cpu().numpy()
    cmc, mAP = evaluate(cosine_distance(f[q], f[g]), pid[q], pid[g], cam[q], cam[g])
    fn = camera_normalise(f, cam)  # same fingerprints with each camera's average removed
    cmc_n, mAP_n = evaluate(cosine_distance(fn[q], fn[g]), pid[q], pid[g], cam[q], cam[g])
    return cmc[0], cmc[4], mAP, effective_rank(feats), cmc_n[0], mAP_n


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- data: everything on the GPU
    cache = load_frame_cache(args.root)
    frames = cache["frames"].to(device)
    masks = None
    if args.bg_swap_p > 0:  # person masks from scripts/make_masks.py
        masks = torch.load(Path(args.root) / "masks_cache.pt").to(device)
    train_people, test_people = load_split(args.root, args.split)
    train_frames = frames_of_clips(cache, select_clips(cache, train_people)).to(device)
    test_clips = select_clips(cache, test_people)
    steps_per_epoch = len(train_frames) // args.batch
    print(f"{len(train_frames)} training frames, {steps_per_epoch} steps/epoch, "
          f"{len(test_clips)} test clips")

    # ---- model, loss, optimiser
    encoder = (vit_tiny() if args.model == "tiny" else vit_small()).to(device)
    model = LeJEPA(encoder).to(device)
    sigreg = SIGReg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # Learning rate: ramp up for `warmup` epochs (big early steps on random weights are unstable),
    # then slowly decrease along a cosine curve (smaller steps to settle at the end).
    total, warm = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "loss", "invariance", "sigreg", "lr", "rank1", "rank5", "mAP", "eff_rank", "seconds", "rank1_camnorm", "mAP_camnorm"])

    # Epoch 0 = untrained network: a free extra baseline ("architecture alone, no learning")
    r1, r5, mAP, er, r1n, mAPn = run_eval(encoder, frames, cache, test_clips)
    print(f"epoch   0 (untrained): Rank-1 {r1:.1%}  mAP {mAP:.1%}  eff.rank {er:.1f}  "
          f"| camera-normalised: Rank-1 {r1n:.1%}  mAP {mAPn:.1%}")
    log.writerow([0, "", "", "", "", r1, r5, mAP, er, 0, r1n, mAPn])

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(train_frames), device=device)
        sums = torch.zeros(3, device=device)
        for step in range(steps_per_epoch):
            idx = train_frames[perm[step * args.batch:(step + 1) * args.batch]]
            batch = frames[idx]
            views = make_views(batch, args.n_global, args.n_local,
                               local_scale=tuple(args.local_scale), centre=args.centre,
                               grey_p=args.grey_p, channel_gain=args.channel_gain,
                               masks_u8=masks[idx] if masks is not None else None, bg_swap_p=args.bg_swap_p)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, z = model(views)
            loss, inv, reg = lejepa_loss(z, args.n_global, sigreg, args.lam)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sums += torch.stack([loss.detach(), inv.detach(), reg.detach()])

        loss_m, inv_m, reg_m = (sums / steps_per_epoch).tolist()
        lr = sched.get_last_lr()[0]
        row = [epoch, loss_m, inv_m, reg_m, lr, "", "", "", "", round(time.time() - start), "", ""]
        msg = (f"epoch {epoch:3d}: loss {loss_m:.4f}  invariance {inv_m:.4f}  sigreg {reg_m:.3f}  "
               f"lr {lr:.1e}  ({time.time() - start:.0f} s)")

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            r1, r5, mAP, er, r1n, mAPn = run_eval(encoder, frames, cache, test_clips)
            row[5:9] = [r1, r5, mAP, er]
            row[10:12] = [r1n, mAPn]
            msg += (f"\n           Rank-1 {r1:.1%}  Rank-5 {r5:.1%}  mAP {mAP:.1%}  eff.rank {er:.1f}"
                    f"  | camera-normalised: Rank-1 {r1n:.1%}  mAP {mAPn:.1%}")
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch},
                       out / f"checkpoint_ep{epoch:03d}.pt")  # keep one per evaluation, to compare later
        print(msg)
        log.writerow(row)
        log_f.flush()

    log_f.close()
    print(f"\nDone. Log and checkpoint in {out}")


if __name__ == "__main__":
    main()
