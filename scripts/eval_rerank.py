"""
Re-ranking for trained V-JEPA heads (no training).

For each run: load its best_val.pt, compute fingerprints for validation and test, then
  1. pick k1 and lam for re-ranking on VALIDATION people (grid search; validation decides),
  2. report test scores with and without re-ranking (standard and cross-camera-only retrieval).
Works for runs from train_vjepa_supervised.py and train_vjepa_head.py.

Run from the project root (jepa-reid):
    python scripts/eval_rerank.py --runs vjepa_sup_jepa vjepa_sup_only
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from jepa_reid.data.mars import load_cache
from jepa_reid.eval import cosine_distance, evaluate
from jepa_reid.eval.rerank import k_reciprocal_rerank
from jepa_reid.eval.vjepa_report import head_fingerprints
from jepa_reid.models.vjepa import CENTRE_REGIONS, token_dir
from jepa_reid.models.vjepa_head import ResidualVJEPAHead, VJEPAHead


def build_head(ckpt, D, device):
    a = ckpt["args"]
    k = a["white_dim"]
    z, zw = torch.zeros(D), torch.zeros(D, k)
    if a.get("head", "scratch") == "residual":
        head = ResidualVJEPAHead(z, zw, z, zw, CENTRE_REGIONS, hidden=a["hidden"], mo_dim=a["mo_dim"])
    else:
        head = VJEPAHead(z, zw, hidden=a["hidden"], id_dim=a["id_dim"], mo_dim=a["mo_dim"])
    head.load_state_dict(ckpt["head"])          # loads the real whitening buffers too
    return head.to(device).eval()


def scores(d, data, q, g):
    pid, cam = data["pid"], data["cam"]
    cmc, mAP = evaluate(d, pid[q], pid[g], cam[q], cam[g])
    cmc_x, mAP_x = evaluate(d, pid[q], pid[g], cam[q], cam[g], cross_camera_only=True)
    return dict(rank1=float(cmc[0]), rank5=float(cmc[4]), mAP=float(mAP), rank1_cross=float(cmc_x[0]),
                mAP_cross=float(mAP_x))


def line(name, r):
    return (f"  {name:<28} R1 {r['rank1']:.1%}  R5 {r['rank5']:.1%}  mAP {r['mAP']:.1%} | "
            f"cross-camera R1 {r['rank1_cross']:.1%}  mAP {r['mAP_cross']:.1%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--size", default="base")
    p.add_argument("--k1-grid", default="10,20,30")
    p.add_argument("--lam-grid", default="0.1,0.3,0.5")
    p.add_argument("--k2", type=int, default=6)
    args = p.parse_args()
    device = "cuda"
    k1s = [int(x) for x in args.k1_grid.split(",")]
    lams = [float(x) for x in args.lam_grid.split(",")]

    tdir = token_dir(args.root, args.size)
    val_tok = torch.from_numpy(np.load(tdir / "val_tokens.npy")).to(device)
    te_tok = torch.from_numpy(np.load(tdir / "test_tokens.npy")).to(device)
    val, test = load_cache(args.root, "val"), load_cache(args.root, "test")
    vq = vg = np.ones(len(val["pid"]), dtype=bool)                  # validation: all-vs-all
    tq, tg = test["is_query"], ~test["is_query"]

    for run in args.runs:
        out = Path("outputs/runs") / run
        ckpt = torch.load(out / "best_val.pt", map_location=device)
        head = build_head(ckpt, te_tok.shape[-1], device)
        fv, ft = head_fingerprints(head, val_tok), head_fingerprints(head, te_tok)
        print(f"\n=== {run} (head from epoch {ckpt['epoch']})")

        # 1. choose re-ranking settings on validation people
        base_val = scores(cosine_distance(fv, fv), val, vq, vg)
        print(line("val, no re-ranking", base_val))
        best = None
        for k1 in k1s:
            for lam in lams:
                r = scores(k_reciprocal_rerank(fv, vq, vg, k1=k1, k2=args.k2, lam=lam, device=device), val, vq, vg)
                print(line(f"val, k1={k1} lam={lam}", r))
                if best is None or r["mAP"] > best[2]["mAP"]:
                    best = (k1, lam, r)
        k1, lam, _ = best
        print(f"  -> chosen on validation: k1={k1}, lam={lam}")

        # 2. test, with and without
        t0 = time.time()
        base = scores(cosine_distance(ft[tq], ft[tg]), test, tq, tg)
        rr = scores(k_reciprocal_rerank(ft, tq, tg, k1=k1, k2=args.k2, lam=lam, device=device), test, tq, tg)
        print("TEST:")
        print(line("no re-ranking", base))
        print(line(f"re-ranked (k1={k1}, lam={lam})", rr) + f"   ({time.time() - t0:.0f} s)")
        (out / "rerank.json").write_text(json.dumps(
            {"k1": k1, "k2": args.k2, "lam": lam, "test": base, "test_reranked": rr}, indent=2))


if __name__ == "__main__":
    main()
