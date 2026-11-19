"""Shared helpers for heads trained on saved V-JEPA tokens: whitening, the frozen readout, full test report."""

import torch

from . import cosine_distance, evaluate
from .camera_probe import camera_probe
from .mars_eval import camera_grouping


def fit_whitening(x, k):
    """PCA whitening fitted on samples x [M, D]: returns mean [D] and projection [D, k]."""
    x = x.float()
    mu = x.mean(dim=0)
    cov = (x - mu).T @ (x - mu) / len(x)
    evals, evecs = torch.linalg.eigh(cov)                     # ascending order
    evals, evecs = evals.flip(0)[:k], evecs.flip(1)[:, :k]
    return mu, evecs / (evals.clamp_min(1e-6).sqrt() + 1e-4)


@torch.no_grad()
def centre_pooled(tokens, centre_regions, chunk=2048):
    """No training: average the centre-column regions over all time steps. tokens [N, S, R, D] -> [N, D]."""
    return torch.cat([tokens[i:i + chunk, :, centre_regions].float().mean(dim=(1, 2))
                      for i in range(0, len(tokens), chunk)])


@torch.no_grad()
def head_fingerprints(head, tokens, chunk=2048):
    """head.fingerprint over all tokens in chunks, in eval mode -> numpy [N, d]."""
    was_training = head.training
    head.eval()
    out = torch.cat([head.fingerprint(tokens[i:i + chunk]) for i in range(0, len(tokens), chunk)])
    head.train(was_training)
    return out.float().cpu().numpy()


def full_report(name, f, test):
    """Test-set report: Rank-1/mAP, cross-camera-only retrieval, NN-same-camera, camera probe."""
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
