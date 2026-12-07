"""
Temporal LeJEPA: LeJEPA's objective applied across time.

A clip of T frames of one person (T_ctx past frames, then T_tgt future frames):
  encoder (the same ViT as the baseline) -> one summary per frame
  projector (same as the baseline)       -> z per frame (the space the loss works in)
  predictor (small transformer)          -> from the past z's, predict the future z's

Loss = (1 - lam) * prediction error + lam * SIGReg(all z's)       (same lam, same SIGReg)
No teacher network, no stop-gradient: SIGReg alone prevents collapse, exactly as in LeJEPA.
At test time the predictor is discarded; fingerprints come from the encoder, as for the baseline.

What the predictor sees: the past frames' z plus a "which time step" tag on every token, and
one placeholder token per future step ("predict frame t+k here"). Attention lets every
placeholder look at all past frames.
"""

import torch
import torch.nn as nn

from .lejepa import Projector


class TemporalPredictor(nn.Module):
    def __init__(self, dim=256, n_ctx=4, n_tgt=4, depth=2, heads=4):
        super().__init__()
        self.n_ctx, self.n_tgt = n_ctx, n_tgt
        self.time_embed = nn.Parameter(torch.zeros(1, n_ctx + n_tgt, dim))   # "which time step"
        self.future_token = nn.Parameter(torch.zeros(1, 1, dim))             # placeholder to fill in
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=dim * 4, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        nn.init.trunc_normal_(self.future_token, std=0.02)

    def forward(self, z_ctx):
        """z_ctx [B, n_ctx, D] -> predicted z for the future steps [B, n_tgt, D]"""
        B = z_ctx.shape[0]
        x = torch.cat([z_ctx, self.future_token.expand(B, self.n_tgt, -1)], dim=1) + self.time_embed
        x = self.norm(self.blocks(x))
        return self.out(x[:, self.n_ctx:])


class TemporalLeJEPA(nn.Module):
    def __init__(self, encoder, n_ctx=4, n_tgt=4, proj_hidden=1024, proj_dim=256, pred_depth=2, n_parts=0):
        super().__init__()
        self.encoder = encoder
        self.projector = Projector(encoder.dim, proj_hidden, proj_dim)
        self.predictor = TemporalPredictor(proj_dim, n_ctx, n_tgt, depth=pred_depth)
        self.n_ctx, self.n_tgt = n_ctx, n_tgt
        # E7 (EXP-050): body-part prediction. The patch tokens of each frame are averaged in n_parts horizontal bands
        # (head to feet); a second projector + predictor predict every future frame's bands from the past frames'
        # bands. One token per (time step, band), so the predictor knows which band of which frame it fills in.
        self.n_parts = n_parts
        if n_parts:
            self.part_projector = Projector(encoder.dim, proj_hidden, proj_dim)
            self.part_predictor = TemporalPredictor(proj_dim, n_ctx * n_parts, n_tgt * n_parts, depth=pred_depth)

    def _bands(self, patches):
        """patch tokens [N, gh*gw, D] -> band summaries [N, n_parts, D] (mean over each horizontal band)"""
        gh, gw = self.encoder.patch_embed.grid
        p = patches.view(patches.shape[0], gh, gw, -1)
        return torch.stack([b.mean(dim=(1, 2)) for b in p.chunk(self.n_parts, dim=1)], dim=1)

    def forward_parts(self, ctx, tgt):
        """Like forward(..., return_emb=True), plus the parts: returns
        (z_ctx, z_tgt, pred, emb, zp_ctx [B, n_ctx*P, K], zp_tgt [B, n_tgt*P, K], pred_p [B, n_tgt*P, K])"""
        B, P = ctx.shape[0], self.n_parts
        x = torch.cat([ctx.flatten(0, 1), tgt.flatten(0, 1)])
        emb, patches = self.encoder(x, return_patches=True)
        z = self.projector(emb)
        z_ctx = z[:B * self.n_ctx].view(B, self.n_ctx, -1)
        z_tgt = z[B * self.n_ctx:].view(B, self.n_tgt, -1)
        e = torch.cat([emb[:B * self.n_ctx].view(B, self.n_ctx, -1), emb[B * self.n_ctx:].view(B, self.n_tgt, -1)], dim=1)
        zp = self.part_projector(self._bands(patches).flatten(0, 1)).view(len(x), P, -1)
        zp_ctx = zp[:B * self.n_ctx].reshape(B, self.n_ctx * P, -1)
        zp_tgt = zp[B * self.n_ctx:].reshape(B, self.n_tgt * P, -1)
        return z_ctx, z_tgt, self.predictor(z_ctx), e, zp_ctx, zp_tgt, self.part_predictor(zp_ctx)

    def forward(self, ctx, tgt, return_emb=False):
        """ctx [B, n_ctx, 3, H, W] (past), tgt [B, n_tgt, 3, H, W] (future)
        -> z_ctx [B, n_ctx, K], z_tgt [B, n_tgt, K], pred [B, n_tgt, K]
        return_emb=True also returns the encoder outputs (fingerprints) of all frames, [B, n_ctx + n_tgt, D]."""
        B = ctx.shape[0]
        x = torch.cat([ctx.flatten(0, 1), tgt.flatten(0, 1)])      # one pass through the encoder
        emb = self.encoder(x)
        z = self.projector(emb)
        z_ctx = z[:B * self.n_ctx].view(B, self.n_ctx, -1)
        z_tgt = z[B * self.n_ctx:].view(B, self.n_tgt, -1)
        if return_emb:
            e = torch.cat([emb[:B * self.n_ctx].view(B, self.n_ctx, -1), emb[B * self.n_ctx:].view(B, self.n_tgt, -1)], dim=1)
            return z_ctx, z_tgt, self.predictor(z_ctx), e
        return z_ctx, z_tgt, self.predictor(z_ctx)


def temporal_loss(z_ctx, z_tgt, pred, sigreg, lam):
    z_ctx, z_tgt, pred = z_ctx.float(), z_tgt.float(), pred.float()
    prediction = (pred - z_tgt).pow(2).mean()
    reg = sigreg(torch.cat([z_ctx, z_tgt], dim=1).flatten(0, 1))
    loss = (1 - lam) * prediction + lam * reg
    # Diagnostic only (no gradient): error of the lazy guess "future = average of the past".
    # If the predictor beats this, it has learned something about motion, not just identity.
    with torch.no_grad():
        copy = (z_ctx.mean(dim=1, keepdim=True) - z_tgt).pow(2).mean()
    return loss, prediction, reg, copy
