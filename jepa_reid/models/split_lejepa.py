"""
Split Temporal LeJEPA: the frame summary is split into "who" (identity) and "how they move" (motion).

  encoder (ViT)            -> frame summary e [D]
  identity head (small MLP) -> who  [id_dim]   forced to be the SAME for every frame of a clip
                                                and to match across cross-camera pseudo-pairs
  motion head  (small MLP)  -> how  [mo_dim]   free to change from frame to frame
  predictor                 -> from past (who, how), predict future (who, how)

Because "who" may not change within a clip, every change the predictor needs must be carried by
"how". Re-ID fingerprint = the "who" part only (motion can't leak into it).
"""

import torch
import torch.nn as nn

from .temporal_lejepa import TemporalPredictor


def mlp(i, h, o):
    # The final BatchNorm rescales every output dimension to mean 0 / spread 1, i.e. the shape SIGReg
    # asks for, so the new (randomly initialised) heads don't start with a huge SIGReg penalty.
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o), nn.BatchNorm1d(o))


class SplitTemporalLeJEPA(nn.Module):
    def __init__(self, encoder, n_ctx=4, n_tgt=4, id_dim=128, mo_dim=64, pred_depth=2):
        super().__init__()
        self.encoder = encoder
        self.id_head = mlp(encoder.dim, 512, id_dim)
        self.mo_head = mlp(encoder.dim, 256, mo_dim)
        self.predictor = TemporalPredictor(id_dim + mo_dim, n_ctx, n_tgt, depth=pred_depth, heads=4)
        self.id_dim, self.n_ctx, self.n_tgt = id_dim, n_ctx, n_tgt

    def embed(self, x):
        e = self.encoder(x)
        return self.id_head(e), self.mo_head(e)

    def identity_fingerprint(self, x):
        """Frames [N, 3, H, W] -> identity vectors [N, id_dim] (the re-ID fingerprint)."""
        return self.id_head(self.encoder(x))
