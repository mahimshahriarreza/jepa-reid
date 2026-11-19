"""
EXP-020: FINE-TUNE the last blocks of V-JEPA 2.1 ViT-B with identity labels (one definitive run).

Everything up to now kept V-JEPA frozen; the head memorised the training people within ~10 epochs, so the
frozen features were the limit. Here the last --train-blocks transformer blocks (default 4 of 12) and the
final norm learn too, so the features themselves adapt to re-identification.

Decisions (and why):
  * Start from the trained frozen-feature head (--init-run, default vjepa_sup_only: 53.7% R1 / 38.3% mAP).
    A random head would send large, noisy gradients into V-JEPA in the first steps and damage it
    ("linear-probe-then-fine-tune", Kumar et al. 2022). With a trained head, epoch 0 = the frozen result.
  * Small learning rate for V-JEPA (2e-5), larger for the head (2e-4), 1 warm-up epoch, cosine decay,
    gradient clipping: change the pretrained world model gently.
  * Fresh augmentation every step (clip-consistent crop/flip/colour/background swap, random time window),
    instead of the 4 fixed saved versions -- more variety against memorising 525 people.
  * Same losses as the best frozen run: ID (cross-entropy, label smoothing) + batch-hard triplet.
    JEPA future prediction is OFF by default (it was neutral on ViT-B and hurt on ViT-L); --jepa-weight
    turns it on.
  * The first 8 blocks stay frozen. PyTorch records nothing for them (no parameter there needs a gradient),
    so they cost the same as before and use no extra memory.
  * Validation people pick the epoch; test is scored once at the end, with and without re-ranking
    (k1=20, lam=0.1: the setting validation chose in every earlier run).

Run from the project root (jepa-reid):
    python scripts/train_vjepa_finetune.py --name vjepa_ft4
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_reid.data.clip_augment import augment_clips, plain_clips
from jepa_reid.data.mars import load_cache, load_split
from jepa_reid.eval import evaluate
from jepa_reid.eval.mars_eval import describe, score
from jepa_reid.eval.rerank import k_reciprocal_rerank
from jepa_reid.eval.vjepa_report import full_report
from jepa_reid.losses import SIGReg
from jepa_reid.models.vjepa import CENTRE_REGIONS, CLIP_FRAMES, encode_regions, load_vjepa, token_dir
from jepa_reid.models.vjepa_head import head_from_checkpoint

T = CLIP_FRAMES


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base")
    p.add_argument("--init-run", default="vjepa_sup_only", help="frozen-feature run whose head starts training")
    p.add_argument("--train-blocks", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--P", type=int, default=8, help="people per step")
    p.add_argument("--K", type=int, default=4, help="tracklets per person per step")
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=1.0, help="warm-up length in epochs")
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--smooth", type=float, default=0.1)
    p.add_argument("--jepa-weight", type=float, default=0.0)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--min-window", type=float, default=0.5, help="random time window: at least this share of the tracklet")
    p.add_argument("--eval-chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def batch_hard_triplet(f, labels, margin):
    f = F.normalize(f, dim=1)
    d = 1 - f @ f.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(f), dtype=torch.bool, device=f.device)
    hardest_pos = d.masked_fill(~same | eye, -1.0).max(dim=1).values
    hardest_neg = d.masked_fill(same, 9.0).min(dim=1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean(), (hardest_pos < hardest_neg).float().mean()


def gather(cache, rows, key, ch):
    """Frames (or masks) for a [n, T] array of cache rows -> uint8 tensor [n, T, ch, 128, 64]."""
    uniq, inv = np.unique(rows.ravel(), return_inverse=True)
    return torch.from_numpy(np.array(cache[key][uniq])[inv]).view(len(rows), T, ch, 128, 64)


def random_rows(start, length, rng, min_window):
    """16 evenly spaced frames inside a random time window covering >= min_window of the tracklet."""
    w = max(1, int(round(length * rng.uniform(min_window, 1.0))))
    a = rng.integers(0, length - w + 1)
    return start + a + np.linspace(0, w - 1, T).round().astype(np.int64)


@torch.no_grad()
def fingerprints(encoder, head, cache, device, chunk):
    """Plain clips of a val/test cache (16 frames per tracklet, stored consecutively) -> numpy [N, d]."""
    head.eval()
    n, out = len(cache["pid"]), []
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        f = torch.from_numpy(np.array(cache["frames"][i * T:j * T])).to(device).view(j - i, T, 3, 128, 64)
        out.append(head.fingerprint(encode_regions(encoder, plain_clips(f))).float().cpu())
    head.train()
    return torch.cat(out).numpy()


def rerank_scores(f, test, k1=20, k2=6, lam=0.1):
    q, g = test["is_query"], ~test["is_query"]
    pid, cam = test["pid"], test["cam"]
    d = k_reciprocal_rerank(f, q, g, k1=k1, k2=k2, lam=lam)
    cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
    cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
    print(f"  re-ranked (k1={k1}, lam={lam}): R1 {cmc[0]:.1%}  mAP {mAP:.1%} | cross-camera R1 {cmc_x[0]:.1%}  "
          f"mAP {mAP_x:.1%}")
    return dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]), mAP_cross=float(mAP_x))


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- data: training people's tracklets (train cache: every 2nd frame, with person masks)
    train, split = load_cache(args.root, "train"), load_split(args.root)
    meta = np.load(token_dir(args.root, args.size) / "train_meta.npz")        # same tracklets + labels as before
    tidx = meta["tidx"]
    assert np.isin(train["pid"][tidx], split["train_pids"]).all(), "train_meta.npz does not match the split"
    classes, label = np.unique(meta["pid"], return_inverse=True)
    C = len(classes)
    by_class = [np.nonzero(label == c)[0] for c in range(C)]
    starts, lengths = train["start"][tidx], train["length"][tidx]
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    print(f"{len(tidx)} training tracklets of {C} people; val {len(val['pid'])}, test {len(test['pid'])} tracklets")

    # ---- V-JEPA: freeze everything, then unfreeze the last blocks and the final norm
    encoder = load_vjepa(args.size, device)
    blocks = getattr(encoder, "blocks", None)
    if not isinstance(blocks, nn.ModuleList):
        raise RuntimeError("V-JEPA encoder has no .blocks list -- cannot choose layers to fine-tune")
    for blk in blocks[-args.train_blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    for name, p in encoder.named_parameters():
        if name.split(".")[0].startswith("norm"):
            p.requires_grad_(True)
    trainable = [n for n, p in encoder.named_parameters() if p.requires_grad]
    tops = sorted({n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("blocks.") else "") for n in trainable})
    bb_params = [p for p in encoder.parameters() if p.requires_grad]
    print(f"Fine-tuning {sum(p.numel() for p in bb_params) / 1e6:.1f}M of "
          f"{sum(p.numel() for p in encoder.parameters()) / 1e6:.0f}M V-JEPA parameters: {', '.join(tops)}")

    # ---- head + classifier from the frozen-feature run (so epoch 0 = the frozen result)
    ckpt = torch.load(Path("outputs/runs") / args.init_run / "best_val.pt", map_location="cpu")
    if ckpt["args"].get("size", "base") != args.size:
        raise RuntimeError(f"--init-run {args.init_run} was trained on '{ckpt['args'].get('size')}' tokens, "
                           f"not '{args.size}'")
    D = encoder.embed_dim if hasattr(encoder, "embed_dim") else ckpt["head"]["white_mu"].shape[0]
    head = head_from_checkpoint(ckpt, D, CENTRE_REGIONS).to(device).train()
    classifier = nn.Linear(head.id_dim, C, bias=False).to(device)
    classifier.load_state_dict(ckpt["classifier"])
    sigreg = SIGReg().to(device)
    print(f"Head + classifier from {args.init_run} (epoch {ckpt['epoch']})")

    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr_backbone},
        {"params": list(head.parameters()) + list(classifier.parameters()), "lr": args.lr_head},
    ], weight_decay=args.wd)
    B = args.P * args.K
    steps = len(tidx) // B
    total, warm = args.epochs * steps, max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    log_f = open(out / "log.csv", "w", newline="")
    cols = ["epoch", "loss", "id_loss", "train_acc", "triplet", "triplet_solved", "prediction", "val_rank1",
            "val_mAP", "seconds"]
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()

    def save_best(epoch):
        state = encoder.state_dict()
        torch.save({"encoder_trainable": {k: state[k] for k in trainable}, "head": head.state_dict(),
                    "classifier": classifier.state_dict(), "args": vars(args), "epoch": epoch}, out / "best_val.pt")

    # ---- epoch 0: nothing trained yet -> must reproduce the frozen-feature head
    start = time.time()
    rv = score(fingerprints(encoder, head, val, device, args.eval_chunk), val["pid"], val["cam"], grouping=False)
    print("epoch  0 (frozen V-JEPA + loaded head)\n   " + describe("val ", rv))
    best, best_epoch = rv["mAP"], 0
    save_best(0)
    log.writerow(dict(epoch=0, val_rank1=rv["rank1"], val_mAP=rv["mAP"], seconds=round(time.time() - start)))

    for epoch in range(1, args.epochs + 1):
        sums, t_epoch = np.zeros(6), time.time()
        for step in range(steps):
            people = rng.choice(C, args.P, replace=False)
            idx = np.concatenate([rng.choice(by_class[c], args.K, replace=len(by_class[c]) < args.K) for c in people])
            rows = np.stack([random_rows(starts[i], lengths[i], rng, args.min_window) for i in idx])
            frames = gather(train, rows, "frames", 3).to(device, non_blocking=True)
            masks = gather(train, rows, "masks", 1).to(device, non_blocking=True)
            y = torch.from_numpy(label[idx]).to(device)

            with torch.no_grad():
                clips = augment_clips(frames, masks)
            who, how = head(encode_regions(encoder, clips))
            f = who.mean(dim=1)
            logits = classifier(f)
            id_loss = F.cross_entropy(logits, y, label_smoothing=args.smooth)
            tri, solved = batch_hard_triplet(f, y, args.margin)
            loss = id_loss + tri
            prediction = torch.zeros((), device=device)
            if args.jepa_weight > 0:
                pred, target = head.predict(who, how)
                prediction = (pred - target).pow(2).mean()
                reg = 0.5 * (sigreg(f) + sigreg(how.reshape(-1, how.shape[-1])))
                loss = loss + args.jepa_weight * ((1 - args.lam) * prediction + args.lam * reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + list(head.parameters()) + list(classifier.parameters()),
                                           args.clip_grad)
            opt.step()
            sched.step()
            acc = (logits.argmax(dim=1) == y).float().mean()
            sums += [loss.item(), id_loss.item(), acc.item(), tri.item(), solved.item(), prediction.item()]
            if epoch == 1 and step == 19:
                per_step = (time.time() - t_epoch) / 20
                print(f"  first 20 steps: {per_step:.2f} s/step -> about {per_step * steps / 60:.0f} min per epoch, "
                      f"{per_step * steps * args.epochs / 60:.0f} min in total (plus evaluation); "
                      f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

        m = sums / steps
        rv = score(fingerprints(encoder, head, val, device, args.eval_chunk), val["pid"], val["cam"], grouping=False)
        row = dict(epoch=epoch, loss=m[0], id_loss=m[1], train_acc=m[2], triplet=m[3], triplet_solved=m[4],
                   prediction=m[5], val_rank1=rv["rank1"], val_mAP=rv["mAP"], seconds=round(time.time() - start))
        msg = (f"epoch {epoch:2d}: loss {m[0]:.3f}  ID {m[1]:.3f} (train acc {m[2]:.0%})  triplet {m[3]:.3f} "
               f"({m[4]:.0%} solved)  ({(time.time() - t_epoch) / 60:.1f} min)\n   " + describe("val ", rv))
        if rv["mAP"] > best:
            best, best_epoch = rv["mAP"], epoch
            save_best(epoch)
            msg += f"\n   new best validation mAP: {rv['mAP']:.1%} -> best_val.pt"
        print(msg)
        log.writerow(row)
        log_f.flush()
    log_f.close()

    # ---- final: best epoch on validation -> test, with and without re-ranking
    ck = torch.load(out / "best_val.pt", map_location=device)
    encoder.load_state_dict(ck["encoder_trainable"], strict=False)
    head.load_state_dict(ck["head"])
    print(f"\nFINAL (epoch {ck['epoch']}, chosen on validation people; scored on test):")
    ft = fingerprints(encoder, head, test, device, args.eval_chunk)
    np.save(out / "test_fingerprints.npy", ft)
    final = {"epoch": ck["epoch"], "test": full_report("fine-tuned", ft, test), "test_reranked": rerank_scores(ft, test)}
    print("  Reference (frozen ViT-B + head, same init): R1 53.7% mAP 38.3% | re-ranked R1 59.5% mAP 51.7%")
    print("  Reference (frozen ViT-L + head, 3 seeds):    R1 57.1% mAP 42.1% | re-ranked R1 62.8% mAP 56.5%")
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}  (total {(time.time() - start) / 60:.0f} min)")


if __name__ == "__main__":
    main()
