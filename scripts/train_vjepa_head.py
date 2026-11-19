"""
EXP-017: train a small "who vs how" head on FROZEN V-JEPA 2.1 tokens -- no identity labels.

Needs the tokens from scripts/extract_vjepa_tokens.py (runs V-JEPA once). Everything here works
on those saved tokens, so a full training run takes minutes.

Per step (B training tracklets, two different saved versions of each -- e.g. plain + background-swapped):
  prediction   past 4 time steps (who, how) -> future 4 (who, how)
  consistency  "who" must be identical across all 8 time steps AND both versions of a clip
               (the versions differ in crop, colours, background -> those can't live in "who")
  cross-camera pseudo-pairs: "who" must pick its partner among all partners from the same two
               cameras (InfoNCE); pairs re-mined from the head's own fingerprints every --mine-every epochs
  SIGReg       on "who" (one per clip version + pair tracklets) and on "how" (every time step)
Loss = (1 - lam) * (prediction + time_weight * consistency + cross_weight * InfoNCE) + lam * SIGReg

Checkpoint chosen on validation people's mAP; final scores on test, incl. cross-camera-only
retrieval and the camera probe. A SANITY CHECK runs first: the frozen centre-regions + whitening
readout recomputed from the saved tokens (expected near 29% Rank-1 / 39% cross-camera); its
fingerprints also provide the first pseudo-pairs.

Two heads (--head):
  residual (default)  starts as the frozen readout and learns a zero-initialised correction, so it
                      begins at the readout's score; epoch 0 is evaluated and can win on validation
  scratch             EXP-017a: everything learned from scratch (fell to 16.4% vs the readout's 27.3%)
Pseudo-pairs are re-mined from the best-validation fingerprints so far (never from a worse model).

Ablations are flags: --cross-weight 0 (no pairs), --time-weight 0 (no "who stays the same"),
--pred-weight 0 (no future prediction).

Run from the project root (jepa-reid):
    python scripts/train_vjepa_head.py --name vjepa_head
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from jepa_reid.data.mars import load_cache
from jepa_reid.eval import camera_normalise, cosine_distance, evaluate
from jepa_reid.eval.camera_probe import camera_probe
from jepa_reid.eval.mars_eval import camera_grouping, describe, score
from jepa_reid.eval.pseudo_pairs import cross_camera_mutual_nn
from jepa_reid.losses import SIGReg
from jepa_reid.losses.contrastive import info_nce, orient_and_group, sample_pairs
from jepa_reid.models.vjepa import CENTRE_REGIONS, N_REGIONS, N_SLOTS, token_dir
from jepa_reid.models.vjepa_head import ResidualVJEPAHead, VJEPAHead


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base")
    p.add_argument("--head", default="residual", choices=["residual", "scratch"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=256, help="training tracklets per step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--white-dim", type=int, default=256, help="whitening keeps this many directions")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--id-dim", type=int, default=128)
    p.add_argument("--mo-dim", type=int, default=64)
    p.add_argument("--pred-weight", type=float, default=1.0)
    p.add_argument("--time-weight", type=float, default=1.0)
    p.add_argument("--cross-weight", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--groups-per-step", type=int, default=3)
    p.add_argument("--pairs-per-group", type=int, default=16)
    p.add_argument("--keep-frac", type=float, default=0.75)
    p.add_argument("--mine-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def fit_whitening(x, k):
    """PCA whitening fitted on samples x [M, D]: returns mean [D] and projection [D, k]."""
    x = x.float()
    mu = x.mean(dim=0)
    cov = (x - mu).T @ (x - mu) / len(x)
    evals, evecs = torch.linalg.eigh(cov)                     # ascending order
    evals, evecs = evals.flip(0)[:k], evecs.flip(1)[:, :k]
    return mu, evecs / (evals.clamp_min(1e-6).sqrt() + 1e-4)


@torch.no_grad()
def head_fingerprints(head, tokens, chunk=2048):
    head.eval()
    out = torch.cat([head.fingerprint(tokens[i:i + chunk]) for i in range(0, len(tokens), chunk)])
    head.train()
    return out.float().cpu().numpy()


@torch.no_grad()
def centre_pooled(tokens, chunk=2048):
    """No training: average the centre-column regions over all time steps -> [N, D]."""
    return torch.cat([tokens[i:i + chunk, :, CENTRE_REGIONS].float().mean(dim=(1, 2))
                      for i in range(0, len(tokens), chunk)])


def mine(feats, cams, keep_frac):
    pairs, sims = cross_camera_mutual_nn(camera_normalise(feats, cams), cams)
    keep = np.argsort(-sims)[:max(1, int(len(pairs) * keep_frac))]
    return orient_and_group(pairs[keep], cams)


def full_report(name, f, test):
    pid, cam, isq = test["pid"], test["cam"], test["is_query"]
    q, g, real = isq, ~isq, pid > 0
    d = cosine_distance(f[q], f[g])
    cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
    cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
    nn, chance = camera_grouping(f, pid, cam)
    probe, _ = camera_probe(f[real], cam[real], pid[real])
    print(f"  {name}: R1 {cmc[0]:.1%}  mAP {mAP:.1%} | cross-camera R1 {cmc_x[0]:.1%}  mAP {mAP_x:.1%} | "
          f"NN same cam {nn:.0%} (chance {chance:.0%}) | camera probe {probe:.0%}")
    return dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]), mAP_cross=float(mAP_x),
                nn_same_cam=nn, probe=probe)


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
    tr_tok = torch.from_numpy(np.load(tdir / "train_tokens.npy")).to(device)      # [N, V, 8, 8, D]
    val_tok = torch.from_numpy(np.load(tdir / "val_tokens.npy")).to(device)       # [Nv, 8, 8, D]
    te_tok = torch.from_numpy(np.load(tdir / "test_tokens.npy")).to(device)       # [Nt, 8, 8, D]
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    tr_cam = meta["cam"]
    N, V = tr_tok.shape[:2]
    assert len(val["pid"]) == len(val_tok) and len(test["pid"]) == len(te_tok), "token files don't match caches"
    assert tr_tok.shape[2:4] == (N_SLOTS, N_REGIONS), f"token files have layout {tuple(tr_tok.shape[2:4])}, " \
        f"expected {(N_SLOTS, N_REGIONS)} -- re-run extract_vjepa_tokens.py"
    print(f"Tokens: train {tuple(tr_tok.shape)}, val {tuple(val_tok.shape)}, test {tuple(te_tok.shape)}")

    # ---- sanity check: the frozen readout from eval_vjepa_variants.py (centre average, then whitening
    #      fitted on TRAINING fingerprints) -- expected near 29% Rank-1 / 39% cross-camera
    tr_fp = centre_pooled(tr_tok[:, 0])
    smu, sw = fit_whitening(tr_fp, args.white_dim)
    readout = lambda tok: ((centre_pooled(tok) - smu) @ sw).cpu().numpy()
    print("Sanity check (no training): frozen centre regions + whitening (fitted on training fingerprints)")
    sanity = full_report("frozen readout", readout(te_tok), test)
    rv0 = score(readout(val_tok), val["pid"], val["cam"], grouping=False)
    print("  " + describe("frozen readout on val", rv0))

    # ---- the head's whitening: fitted on each training tracklet's regions averaged over time, so it
    #      equalises directions that differ BETWEEN tracklets (people, cameras), not within a clip
    mu, w = fit_whitening(tr_tok[:, 0].float().mean(dim=1).reshape(-1, tr_tok.shape[-1]), args.white_dim)

    # ---- head, loss, optimiser
    if args.head == "residual":
        head = ResidualVJEPAHead(smu, sw, mu, w, CENTRE_REGIONS, hidden=args.hidden, mo_dim=args.mo_dim)
    else:
        head = VJEPAHead(mu, w, hidden=args.hidden, id_dim=args.id_dim, mo_dim=args.mo_dim)
    head = head.to(device)
    sigreg = SIGReg().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = N // args.batch
    total, warm = args.epochs * steps, max(1, args.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    print(f"{N} training tracklets x {V} versions; {steps} steps/epoch; "
          f"head {sum(p.numel() for p in head.parameters() if p.requires_grad) / 1e6:.2f}M parameters")

    log_f = open(out / "log.csv", "w", newline="")
    cols = ["epoch", "loss", "prediction", "copy_baseline", "consistency", "info_nce", "sigreg", "pairs",
            "pair_precision", "val_rank1", "val_mAP", "test_rank1", "test_mAP", "test_rank1_camnorm",
            "test_mAP_camnorm", "test_nn_same_cam", "seconds"]
    log = csv.DictWriter(log_f, fieldnames=cols)
    log.writeheader()

    state = {"best": -1.0, "train_fp": readout(tr_tok[:, 0])}   # pairs always come from the best model so far

    def evaluate_now(epoch, row):
        rv = score(head_fingerprints(head, val_tok), val["pid"], val["cam"], grouping=False)
        rt = score(head_fingerprints(head, te_tok), test["pid"], test["cam"], test["is_query"])
        row.update(val_rank1=rv["rank1"], val_mAP=rv["mAP"], test_rank1=rt["rank1"], test_mAP=rt["mAP"],
                   test_rank1_camnorm=rt["rank1_camnorm"], test_mAP_camnorm=rt["mAP_camnorm"],
                   test_nn_same_cam=rt["nn_same_cam"])
        msg = "\n   " + describe("val ", rv) + "\n   " + describe("test", rt)
        if rv["mAP"] > state["best"]:
            state["best"] = rv["mAP"]
            state["train_fp"] = head_fingerprints(head, tr_tok[:, 0])
            torch.save({"head": head.state_dict(), "args": vars(args), "epoch": epoch}, out / "best_val.pt")
            msg += f"\n   new best validation mAP: {rv['mAP']:.1%} -> best_val.pt"
        return msg

    start = time.time()
    if args.head == "residual":                    # before any training the head IS the frozen readout
        row = dict(epoch=0, seconds=0)
        print("epoch   0: untrained (= frozen readout)" + evaluate_now(0, row))
        log.writerow(row)
    pairs, group = mine(state["train_fp"], tr_cam, args.keep_frac)
    for epoch in range(1, args.epochs + 1):
        if epoch > 1 and (epoch - 1) % args.mine_every == 0:
            pairs, group = mine(state["train_fp"], tr_cam, args.keep_frac)
        precision = float((meta["pid"][pairs[:, 0]] == meta["pid"][pairs[:, 1]]).mean())   # logging only
        if epoch == 1 or (epoch - 1) % args.mine_every == 0:
            people = len(np.unique(meta["pid"][pairs.ravel()]))
            print(f"  pseudo-pairs: {len(pairs)} covering {people} people ({precision:.0%} correct -- labels used "
                  f"for logging only)")

        sums = np.zeros(6)
        order = rng.permutation(N)
        for step in range(steps):
            idx = torch.from_numpy(order[step * args.batch:(step + 1) * args.batch]).to(device)
            va = torch.randint(0, V, (len(idx),), device=device)
            vb = (va + torch.randint(1, V, (len(idx),), device=device)) % V        # a different version
            toks = torch.cat([tr_tok[idx, va], tr_tok[idx, vb]])                    # [2B, 8, 8, D]
            pk, pg = sample_pairs(pairs, group, args.groups_per_step, args.pairs_per_group, rng)
            pv = torch.randint(0, V, (len(pk), 2), device=device)
            ptok = torch.cat([tr_tok[torch.from_numpy(pk[:, 0]).to(device), pv[:, 0]],
                              tr_tok[torch.from_numpy(pk[:, 1]).to(device), pv[:, 1]]])

            who, how = head(torch.cat([toks, ptok]))                                # [2B + 2P, 8, ...]
            n = len(toks)
            cw, ch = who[:n], how[:n]
            pred, target = head.predict(cw, ch)
            prediction = (pred - target).pow(2).mean()
            with torch.no_grad():
                past = torch.cat([cw, ch], dim=2)[:, :head.n_ctx].mean(dim=1, keepdim=True)
                copy = (past - target).pow(2).mean()
            B = len(idx)
            both = torch.cat([cw[:B], cw[B:]], dim=1)                               # 16 "who" per tracklet
            consistency = (both - both.mean(dim=1, keepdim=True)).pow(2).mean()
            pw = who[n:].mean(dim=1)
            P = len(pk)
            nce = info_nce(pw[:P], pw[P:], torch.from_numpy(pg).to(device), args.tau)
            reg = 0.5 * (sigreg(torch.cat([cw.mean(dim=1), pw])) + sigreg(ch.reshape(-1, ch.shape[-1])))
            loss = (1 - args.lam) * (args.pred_weight * prediction + args.time_weight * consistency
                                     + args.cross_weight * nce) + args.lam * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sums += [loss.item(), prediction.item(), copy.item(), consistency.item(), nce.item(), reg.item()]

        m = sums / steps
        row = dict(epoch=epoch, loss=m[0], prediction=m[1], copy_baseline=m[2], consistency=m[3], info_nce=m[4],
                   sigreg=m[5], pairs=len(pairs), pair_precision=precision, seconds=round(time.time() - start))
        msg = (f"epoch {epoch:3d}: loss {m[0]:.3f}  prediction {m[1]:.3f} (copy {m[2]:.3f})  "
               f"who-consistency {m[3]:.3f}  InfoNCE {m[4]:.3f}  sigreg {m[5]:.2f}  ({row['seconds']} s)")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            msg += evaluate_now(epoch, row)
        print(msg)
        log.writerow(row)
        log_f.flush()
    log_f.close()

    # ---- final: checkpoint chosen on validation, full report on test
    ckpt = torch.load(out / "best_val.pt", map_location=device)
    head.load_state_dict(ckpt["head"])
    print(f"\nFINAL (head from epoch {ckpt['epoch']}, chosen on validation people; scored on test):")
    final = {"sanity_frozen_readout": sanity, "sanity_val_mAP": rv0["mAP"], "epoch": ckpt["epoch"],
             "head": full_report("trained head", head_fingerprints(head, te_tok), test)}
    print(f"  frozen readout: R1 {sanity['rank1']:.1%}  mAP {sanity['mAP']:.1%} | cross-camera R1 "
          f"{sanity['rank1_cross']:.1%}  mAP {sanity['mAP_cross']:.1%} | camera probe {sanity['probe']:.0%}")
    print("  Reference: Temporal LeJEPA + contrastive R1 36.0% / mAP 18.9%, cross-camera R1 41.2% / 21.9%, probe 72%")
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Saved {out / 'final.json'}")


if __name__ == "__main__":
    main()
