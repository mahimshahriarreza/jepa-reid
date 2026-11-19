"""
EXP-018: SUPERVISED head on FROZEN V-JEPA 2.1 tokens, using MARS identity labels.

The label-free heads (EXP-017) could not beat a fixed readout: without labels nothing tells the head
which differences are "a different person" and which are "the same person, other camera". Labels do.

Training people only (the 100 validation people and all test people stay unseen). Each step samples
P people x K tracklets (P x K "PK sampling"), each tracklet as a random saved version (plain or
augmented: crop, colours, background swap). Losses:
  ID loss      cross-entropy: classify the fingerprint into one of the training people (label smoothing)
  triplet      batch-hard: each tracklet's hardest same-person example must be closer than its
               hardest other-person example, by --margin (cosine distance). Same-person examples are
               often from another camera, so this directly trains "same person across cameras".
  JEPA (aux)   the temporal world-model part kept as a regulariser: past 4 time steps (who, how) ->
               future 4, plus SIGReg. Turn off with --jepa-weight 0 to measure what it adds.
Loss = id_weight * ID + tri_weight * triplet + jepa_weight * ((1 - lam) * prediction + lam * SIGReg)

Checkpoint chosen on validation people's mAP; final scores on test (incl. cross-camera-only, camera probe).

Run from the project root (jepa-reid):
    python scripts/train_vjepa_supervised.py --name vjepa_sup_jepa
    python scripts/train_vjepa_supervised.py --name vjepa_sup_only --jepa-weight 0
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

from jepa_reid.data.mars import load_cache
from jepa_reid.eval.mars_eval import describe, score
from jepa_reid.eval.vjepa_report import centre_pooled, fit_whitening, full_report, head_fingerprints
from jepa_reid.losses import SIGReg
from jepa_reid.models.vjepa import CENTRE_REGIONS, N_REGIONS, N_SLOTS, token_dir
from jepa_reid.models.vjepa_head import ResidualVJEPAHead, VJEPAHead


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base")
    p.add_argument("--head", default="scratch", choices=["scratch", "residual"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--P", type=int, default=32, help="people per step")
    p.add_argument("--K", type=int, default=4, help="tracklets per person per step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--white-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--id-dim", type=int, default=256)
    p.add_argument("--mo-dim", type=int, default=64)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--smooth", type=float, default=0.1, help="label smoothing for the ID loss")
    p.add_argument("--id-weight", type=float, default=1.0)
    p.add_argument("--tri-weight", type=float, default=1.0)
    p.add_argument("--jepa-weight", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def batch_hard_triplet(f, labels, margin):
    """Cosine-distance batch-hard triplet loss; also returns the fraction of tracklets already 'solved'."""
    f = F.normalize(f, dim=1)
    d = 1 - f @ f.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(f), dtype=torch.bool, device=f.device)
    hardest_pos = d.masked_fill(~same | eye, -1.0).max(dim=1).values
    hardest_neg = d.masked_fill(same, 9.0).min(dim=1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean(), (hardest_pos < hardest_neg).float().mean()


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = Path("outputs/runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- saved V-JEPA tokens -> GPU (float16)
    tdir = token_dir(args.root, args.size)
    meta = np.load(tdir / "train_meta.npz")
    tr_tok = torch.from_numpy(np.load(tdir / "train_tokens.npy")).to(device)      # [N, V, 8, 12, D]
    val_tok = torch.from_numpy(np.load(tdir / "val_tokens.npy")).to(device)       # [Nv, 8, 12, D]
    te_tok = torch.from_numpy(np.load(tdir / "test_tokens.npy")).to(device)       # [Nt, 8, 12, D]
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    N, V = tr_tok.shape[:2]
    assert len(val["pid"]) == len(val_tok) and len(test["pid"]) == len(te_tok), "token files don't match caches"
    assert tr_tok.shape[2:4] == (N_SLOTS, N_REGIONS), "token layout mismatch -- re-run extract_vjepa_tokens.py"

    # ---- labels: training people -> classes 0..C-1 (validation/test people are never seen)
    classes, label = np.unique(meta["pid"], return_inverse=True)
    C = len(classes)
    by_class = [np.nonzero(label == c)[0] for c in range(C)]
    label_t = torch.from_numpy(label).to(device)
    print(f"Tokens: train {tuple(tr_tok.shape)} ({C} people), val {tuple(val_tok.shape)}, test {tuple(te_tok.shape)}")

    # ---- reference: the frozen readout (no training)
    smu, sw = fit_whitening(centre_pooled(tr_tok[:, 0], CENTRE_REGIONS), args.white_dim)
    readout = lambda tok: ((centre_pooled(tok, CENTRE_REGIONS) - smu) @ sw).cpu().numpy()
    print("Reference (no training): frozen centre regions + whitening")
    sanity = full_report("frozen readout", readout(te_tok), test)
    rv0 = score(readout(val_tok), val["pid"], val["cam"], grouping=False)
    print("  " + describe("frozen readout on val", rv0))

    # ---- head + classifier
    mu, w = fit_whitening(tr_tok[:, 0].float().mean(dim=1).reshape(-1, tr_tok.shape[-1]), args.white_dim)
    if args.head == "residual":
        head = ResidualVJEPAHead(smu, sw, mu, w, CENTRE_REGIONS, hidden=args.hidden, mo_dim=args.mo_dim)
    else:
        head = VJEPAHead(mu, w, hidden=args.hidden, id_dim=args.id_dim, mo_dim=args.mo_dim)
    head = head.to(device)
    classifier = nn.Linear(head.id_dim, C, bias=False).to(device)
    sigreg = SIGReg().to(device)
    params = list(head.parameters()) + list(classifier.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    B = args.P * args.K
    steps = N // B
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    print(f"{N} training tracklets x {V} versions; {args.P} people x {args.K} tracklets = {B} per step; "
          f"{steps} steps/epoch; head {sum(p.numel() for p in head.parameters() if p.requires_grad) / 1e6:.2f}M "
          f"parameters; JEPA weight {args.jepa_weight}")

    log_f = open(out / "log.csv", "w", newline="")
    cols = ["epoch", "loss", "id_loss", "train_acc", "triplet", "triplet_solved", "prediction", "sigreg",
            "val_rank1", "val_mAP", "test_rank1", "test_mAP", "test_rank1_camnorm", "test_mAP_camnorm",
            "test_nn_same_cam", "seconds"]
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()

    best, start = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        sums = np.zeros(7)
        for step in range(steps):
            people = rng.choice(C, args.P, replace=False)
            idx = np.concatenate([rng.choice(by_class[c], args.K, replace=len(by_class[c]) < args.K)
                                  for c in people])
            idx = torch.from_numpy(idx).to(device)
            ver = torch.randint(0, V, (len(idx),), device=device)
            y = label_t[idx]

            who, how = head(tr_tok[idx, ver])                                       # [B, 8, id], [B, 8, mo]
            f = who.mean(dim=1)
            logits = classifier(f)
            id_loss = F.cross_entropy(logits, y, label_smoothing=args.smooth)
            tri, solved = batch_hard_triplet(f, y, args.margin)
            loss = args.id_weight * id_loss + args.tri_weight * tri
            prediction = reg = torch.zeros((), device=device)
            if args.jepa_weight > 0:
                pred, target = head.predict(who, how)
                prediction = (pred - target).pow(2).mean()
                reg = 0.5 * (sigreg(f) + sigreg(how.reshape(-1, how.shape[-1])))
                loss = loss + args.jepa_weight * ((1 - args.lam) * prediction + args.lam * reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            acc = (logits.argmax(dim=1) == y).float().mean()
            sums += [loss.item(), id_loss.item(), acc.item(), tri.item(), solved.item(), prediction.item(),
                     reg.item()]

        m = sums / steps
        row = dict(epoch=epoch, loss=m[0], id_loss=m[1], train_acc=m[2], triplet=m[3], triplet_solved=m[4],
                   prediction=m[5], sigreg=m[6], seconds=round(time.time() - start))
        msg = (f"epoch {epoch:3d}: loss {m[0]:.3f}  ID {m[1]:.3f} (train acc {m[2]:.0%})  triplet {m[3]:.3f} "
               f"({m[4]:.0%} solved)  prediction {m[5]:.3f}  sigreg {m[6]:.2f}  ({row['seconds']} s)")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            rv = score(head_fingerprints(head, val_tok), val["pid"], val["cam"], grouping=False)
            rt = score(head_fingerprints(head, te_tok), test["pid"], test["cam"], test["is_query"])
            row.update(val_rank1=rv["rank1"], val_mAP=rv["mAP"], test_rank1=rt["rank1"], test_mAP=rt["mAP"],
                       test_rank1_camnorm=rt["rank1_camnorm"], test_mAP_camnorm=rt["mAP_camnorm"],
                       test_nn_same_cam=rt["nn_same_cam"])
            msg += "\n   " + describe("val ", rv) + "\n   " + describe("test", rt)
            if rv["mAP"] > best:
                best = rv["mAP"]
                torch.save({"head": head.state_dict(), "classifier": classifier.state_dict(),
                            "args": vars(args), "epoch": epoch}, out / "best_val.pt")
                msg += f"\n   new best validation mAP: {rv['mAP']:.1%} -> best_val.pt"
        print(msg)
        log.writerow(row)
        log_f.flush()
    log_f.close()

    # ---- final: checkpoint chosen on validation, full report on test
    ckpt = torch.load(out / "best_val.pt", map_location=device)
    head.load_state_dict(ckpt["head"])
    print(f"\nFINAL (head from epoch {ckpt['epoch']}, chosen on validation people; scored on test):")
    final = {"frozen_readout": sanity, "frozen_readout_val_mAP": rv0["mAP"], "epoch": ckpt["epoch"],
             "head": full_report("supervised head", head_fingerprints(head, te_tok), test)}
    print(f"  frozen readout: R1 {sanity['rank1']:.1%}  mAP {sanity['mAP']:.1%} | cross-camera R1 "
          f"{sanity['rank1_cross']:.1%}  mAP {sanity['mAP_cross']:.1%} | camera probe {sanity['probe']:.0%}")
    print("  Reference: Temporal LeJEPA + contrastive (no labels) R1 36.0% / mAP 18.9%, cross-camera R1 41.2% / "
          "21.9%, probe 72%")
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}")


if __name__ == "__main__":
    main()
