"""
Ensemble of already-trained models (no training): average their test fingerprints and score.

Each model's fingerprints are made unit-length, then averaged; comparing averaged fingerprints by cosine is
the same as averaging the models' similarity scores. Different models make slightly different mistakes, so
the average is usually better than any single one. The set of models is FIXED in advance (all fine-tuned
full-resolution ViT-B runs) -- not picked by looking at test scores.

Uses the fingerprints saved at the end of train_vjepa_finetune.py:
  test_fingerprints.npy                (1 clip)
  test_fingerprints_2clips_flip.npy    (2 clips + mirrored)

Run from the project root (jepa-reid):
    python scripts/ensemble_eval.py --runs vjepa_ft8_hr vjepa_ft12_hr vjepa_ft8_hr_cam
"""

import argparse
import json
from pathlib import Path

import numpy as np

from jepa_reid.data.mars import load_cache
from jepa_reid.eval import evaluate
from jepa_reid.eval.rerank import k_reciprocal_rerank
from jepa_reid.eval.vjepa_report import full_report


def unit(f):
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def reranked(f, test, label):
    q, g = test["is_query"], ~test["is_query"]
    d = k_reciprocal_rerank(f, q, g, k1=20, k2=6, lam=0.1)
    cmc, mAP = evaluate(d, test["pid"][q], test["pid"][g], test["cam"][q], test["cam"][g])
    cmc_x, mAP_x = evaluate(d, test["pid"][q], test["pid"][g], test["cam"][q], test["cam"][g], cross_camera_only=True)
    print(f"  {label}, re-ranked: R1 {cmc[0]:.1%}  mAP {mAP:.1%} | cross-camera R1 {cmc_x[0]:.1%}  mAP {mAP_x:.1%}")
    return dict(rank1=float(cmc[0]), mAP=float(mAP), rank1_cross=float(cmc_x[0]), mAP_cross=float(mAP_x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--root", default="data/mars")
    p.add_argument("--cache", default="cache_hr")
    p.add_argument("--name", default="ensemble")
    args = p.parse_args()
    test = load_cache(args.root, "test", args.cache)
    out = {"runs": args.runs}

    for kind, fname in [("1 clip", "test_fingerprints.npy"), ("2 clips + mirrored", "test_fingerprints_2clips_flip.npy")]:
        feats = []
        for r in args.runs:
            path = Path("outputs/runs") / r / fname
            if not path.exists():
                raise SystemExit(f"Missing {path} -- was {r} trained with --cache cache_hr?")
            f = unit(np.load(path).astype(np.float32))
            if len(f) != len(test["pid"]):
                raise SystemExit(f"{path} has {len(f)} rows, the test set has {len(test['pid'])}")
            feats.append(f)
        print(f"\n=== {kind} ===")
        for r, f in zip(args.runs, feats):
            full_report(f"{r} alone", f, test)
        ens = unit(np.mean(feats, axis=0))
        out[kind] = {"ensemble": full_report(f"ENSEMBLE of {len(feats)}", ens, test)}
        out[kind]["ensemble_reranked"] = reranked(ens, test, f"ENSEMBLE of {len(feats)}")
    Path("outputs/runs").joinpath(f"{args.name}.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved outputs/runs/{args.name}.json")


if __name__ == "__main__":
    main()
