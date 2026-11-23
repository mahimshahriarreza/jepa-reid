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

Full resolution (EXP-022): --cache cache_hr trains and tests on native 256x128 frames (build it with
scripts/build_mars_cache_hr.py). Its test clips hold 32 frames, so the final report also scores each tracklet
with 2 interleaved 16-frame clips, and with mirrored copies added ("test-time augmentation": no retraining).
--erase-p adds random erasing.

Run from the project root (jepa-reid):
    python scripts/train_vjepa_finetune.py --name vjepa_ft4
    python scripts/train_vjepa_finetune.py --name vjepa_ft4_hr --cache cache_hr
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
    p.add_argument("--cache", default="cache", help="cache (128x64) or cache_hr (full 256x128)")
    p.add_argument("--erase-p", type=float, default=0.0, help="random erasing probability per clip")
    p.add_argument("--layer-decay", type=float, default=1.0,
                   help="layer-wise learning rates: each block below the top learns this much slower (1 = off)")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="recompute trainable blocks' activations in the backward pass: much less memory, ~30%% slower")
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


def gather(cache, rows, key):
    """Frames (or masks) for a [n, T] array of cache rows -> uint8 tensor [n, T, ch, H, W] (any cache size)."""
    uniq, inv = np.unique(rows.ravel(), return_inverse=True)
    return torch.from_numpy(np.array(cache[key][uniq])[inv]).view(len(rows), T, *cache[key].shape[1:])


def random_rows(start, length, rng, min_window):
    """16 evenly spaced frames inside a random time window covering >= min_window of the tracklet."""
    w = max(1, int(round(length * rng.uniform(min_window, 1.0))))
    a = rng.integers(0, length - w + 1)
    return start + a + np.linspace(0, w - 1, T).round().astype(np.int64)


@torch.no_grad()
def fingerprints(encoder, head, cache, device, chunk, clips=1, flip=False):
    """Val/test tracklets (Ts frames each, stored consecutively) -> numpy [N, d].
    clips=1: one clip of 16 evenly spaced frames (the standard test so far).
    clips=2: two interleaved 16-frame clips (needs Ts >= 32), fingerprints averaged.
    flip:    also the mirrored clip(s), averaged in. Each fingerprint is made unit-length before averaging."""
    head.eval()
    Ts = cache["frames_per_tracklet"]
    if clips == 1 or Ts < 2 * T:
        sets = [np.linspace(0, Ts - 1, T).round().astype(np.int64)]
    else:
        sets = [np.arange(0, 2 * T, 2), np.arange(1, 2 * T, 2)] if Ts == 2 * T else \
               [np.linspace(0, Ts - 1, 2 * T).round().astype(np.int64)[k::2] for k in (0, 1)]
    n, out = len(cache["pid"]), []
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        f = torch.from_numpy(np.array(cache["frames"][i * Ts:j * Ts])).to(device)
        f = f.view(j - i, Ts, *cache["frames"].shape[1:])
        acc = 0
        for sel in sets:
            x = f[:, torch.from_numpy(sel).to(device)]
            for fl in ([False, True] if flip else [False]):
                xx = torch.flip(x, dims=[-1]) if fl else x
                acc = acc + F.normalize(head.fingerprint(encode_regions(encoder, plain_clips(xx))).float(), dim=1)
        out.append(acc.cpu())
    head.train()
    return torch.cat(out).numpy()


def rerank_scores(f, test, k1=20, k2=6, lam=0.1, label="re-ranked"):
    q, g = test["is_query"], ~test["is_query"]
    pid, cam = test["pid"], test["cam"]
    d = k_reciprocal_rerank(f, q, g, k1=k1, k2=k2, lam=lam)
    cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
    cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
    print(f"  {label} (k1={k1}, lam={lam}): R1 {cmc[0]:.1%}  mAP {mAP:.1%} | cross-camera R1 {cmc_x[0]:.1%}  "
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
    train, split = load_cache(args.root, "train", args.cache), load_split(args.root)
    meta = np.load(token_dir(args.root, args.size) / "train_meta.npz")        # same tracklets + labels as before
    tidx = meta["tidx"]
    assert np.isin(train["pid"][tidx], split["train_pids"]).all(), "train_meta.npz does not match the split"
    classes, label = np.unique(meta["pid"], return_inverse=True)
    C = len(classes)
    by_class = [np.nonzero(label == c)[0] for c in range(C)]
    starts, lengths = train["start"][tidx], train["length"][tidx]
    val, test = load_cache(args.root, "val", args.cache), load_cache(args.root, "test", args.cache)
    print(f"Cache '{args.cache}': frames {train['frames'].shape[2]}x{train['frames'].shape[3]}, "
          f"{test['frames_per_tracklet']} stored frames per test tracklet")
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
    if args.grad_checkpoint:                        # keep only block inputs; recompute the inside when learning
        from torch.utils.checkpoint import checkpoint

        def wrap(fwd):
            def run(*a, **k):
                return checkpoint(fwd, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else fwd(*a, **k)
            return run
        for blk in blocks[-args.train_blocks:]:
            blk.forward = wrap(blk.forward)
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

    # learning rates: the top block (and final norm) at lr_backbone, each block below it x layer_decay
    n_blocks, groups = len(blocks), []
    for b in range(n_blocks - args.train_blocks, n_blocks):
        groups.append({"params": [p for p in blocks[b].parameters() if p.requires_grad],
                       "lr": args.lr_backbone * args.layer_decay ** (n_blocks - 1 - b)})
    in_blocks = {id(p) for g in groups for p in g["params"]}
    rest = [p for p in bb_params if id(p) not in in_blocks]
    if rest:
        groups.append({"params": rest, "lr": args.lr_backbone})
    groups.append({"params": list(head.parameters()) + list(classifier.parameters()), "lr": args.lr_head})
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    if args.layer_decay != 1.0:
        print(f"Layer-wise learning rates: block {n_blocks - args.train_blocks} {groups[0]['lr']:.1e} ... "
              f"block {n_blocks - 1} {groups[args.train_blocks - 1]['lr']:.1e}")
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

    def load_batch():                      # runs in a background thread: disk reads overlap GPU work
        people = rng.choice(C, args.P, replace=False)
        idx = np.concatenate([rng.choice(by_class[c], args.K, replace=len(by_class[c]) < args.K) for c in people])
        rows = np.stack([random_rows(starts[i], lengths[i], rng, args.min_window) for i in idx])
        return (gather(train, rows, "frames").pin_memory(), gather(train, rows, "masks").pin_memory(),
                torch.from_numpy(label[idx]))

    prefetch = ThreadPoolExecutor(max_workers=1)
    for epoch in range(1, args.epochs + 1):
        sums, t_epoch = np.zeros(6), time.time()
        nxt = prefetch.submit(load_batch)
        for step in range(steps):
            f_cpu, m_cpu, y = nxt.result()
            if step + 1 < steps:
                nxt = prefetch.submit(load_batch)
            frames = f_cpu.to(device, non_blocking=True)
            masks = m_cpu.to(device, non_blocking=True)
            y = y.to(device)

            with torch.no_grad():
                clips = augment_clips(frames, masks, erase_p=args.erase_p)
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
    final = {"epoch": ck["epoch"], "test": full_report("fine-tuned (1 clip)", ft, test),
             "test_reranked": rerank_scores(ft, test)}
    if test["frames_per_tracklet"] >= 2 * T:            # test-time extras, no retraining
        print("  Test-time extras (same model):")
        f2 = fingerprints(encoder, head, test, device, args.eval_chunk, clips=2)
        final["test_2clips"] = full_report("2 clips per tracklet", f2, test)
        f2f = fingerprints(encoder, head, test, device, args.eval_chunk, clips=2, flip=True)
        np.save(out / "test_fingerprints_2clips_flip.npy", f2f)
        final["test_2clips_flip"] = full_report("2 clips + mirrored", f2f, test)
        final["test_2clips_flip_reranked"] = rerank_scores(f2f, test, label="2 clips + mirrored, re-ranked")
    print("  Reference (fine-tuned at 128x64, vjepa_ft4):   R1 68.3% mAP 53.8% | re-ranked R1 71.8% mAP 67.9%")
    print("  Reference (frozen ViT-B + head, same init): R1 53.7% mAP 38.3% | re-ranked R1 59.5% mAP 51.7%")
    print("  Reference (frozen ViT-L + head, 3 seeds):    R1 57.1% mAP 42.1% | re-ranked R1 62.8% mAP 56.5%")
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}  (total {(time.time() - start) / 60:.0f} min)")


if __name__ == "__main__":
    main()
