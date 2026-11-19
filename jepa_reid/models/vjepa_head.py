"""
A small trainable head on top of FROZEN V-JEPA 2.1 region tokens: "who" vs "how they move".

Input per clip: tokens [8 time steps, 12 regions, D] (saved by scripts/extract_vjepa_tokens.py).

  1. Whitening (fixed, fitted on training tracklets' time-averaged region tokens): equalises V-JEPA's feature directions; this
     single step took frozen V-JEPA from 12% to 29% Rank-1, because a few loud scene/lighting
     directions otherwise drown out identity details.
  2. Learned attention over the 12 regions of each time step (with a learned "where am I" tag per
     region): the head learns which regions show the person, instead of a fixed centre crop.
  3. Split into "who" (identity) and "how" (motion); BatchNorm at the end of each so the outputs
     start in the shape SIGReg asks for.
  4. Predictor: past 4 time steps (who, how) -> future 4 time steps (who, how).
Fingerprint = "who", averaged over the 8 time steps.
"""

import torch
import torch.nn as nn

from .temporal_lejepa import TemporalPredictor


class VJEPAHead(nn.Module):
    def __init__(self, white_mu, white_w, n_slots=8, n_regions=12, hidden=256, id_dim=128, mo_dim=64,
                 n_ctx=4, pred_depth=2):
        super().__init__()
        self.register_buffer("white_mu", white_mu.float())       # [D]
        self.register_buffer("white_w", white_w.float())         # [D, k]
        k = white_w.shape[1]
        self.region_pos = nn.Parameter(torch.zeros(1, 1, n_regions, k))
        self.attn_score = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.value = nn.Linear(k, hidden)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.who = nn.Sequential(nn.Linear(hidden, id_dim), nn.BatchNorm1d(id_dim))
        self.how = nn.Sequential(nn.Linear(hidden, mo_dim), nn.BatchNorm1d(mo_dim))
        self.predictor = TemporalPredictor(id_dim + mo_dim, n_ctx, n_slots - n_ctx, depth=pred_depth, heads=4)
        self.n_slots, self.n_ctx, self.id_dim = n_slots, n_ctx, id_dim
        nn.init.trunc_normal_(self.region_pos, std=0.02)

    def slots(self, tokens):
        """tokens [B, S, R, D] (float16 ok) -> per-time-step features [B, S, hidden], attention [B, S, R]."""
        x = (tokens.float() - self.white_mu) @ self.white_w + self.region_pos     # whiten + position tag
        a = self.attn_score(x).squeeze(-1).softmax(dim=-1)                         # where to look
        return self.trunk((a.unsqueeze(-1) * self.value(x)).sum(dim=2)), a

    def forward(self, tokens):
        """-> who [B, S, id_dim], how [B, S, mo_dim]"""
        h, _ = self.slots(tokens)
        B, S, H = h.shape
        flat = h.reshape(B * S, H)
        return self.who(flat).view(B, S, -1), self.how(flat).view(B, S, -1)

    def predict(self, who, how):
        """Past (who, how) -> predicted future (who, how) concatenated [B, S - n_ctx, id + mo]."""
        z = torch.cat([who, how], dim=2)
        return self.predictor(z[:, :self.n_ctx]), z[:, self.n_ctx:]

    @torch.no_grad()
    def fingerprint(self, tokens):
        who, _ = self(tokens)
        return who.mean(dim=1)


class ResidualVJEPAHead(nn.Module):
    """
    "Do no harm" version of the head: it STARTS as the frozen readout and learns only a correction.

      who_t = readout_t + fix(h_t)
        readout_t  centre regions of time step t, whitened with the readout's whitening (fixed)
        h_t        the learned region-attention features (same path as VJEPAHead)
        fix        a linear layer initialised to ZERO -> at step 0 the fingerprint (who averaged over time)
                   is exactly the frozen readout's fingerprint (27.3% Rank-1 on MARS test)
      how_t = BatchNorm(Linear(h_t))   (motion; free to change from the start)

    So training can only move away from the readout if the losses push it there, and validation can
    still pick "epoch 0" if no amount of training helps. The whitened readout is also already close to
    what SIGReg asks for (whitening makes every direction unit-variance and uncorrelated).
    """

    def __init__(self, read_mu, read_w, white_mu, white_w, centre_regions, n_slots=8, n_regions=12,
                 hidden=256, mo_dim=64, n_ctx=4, pred_depth=2):
        super().__init__()
        self.register_buffer("read_mu", read_mu.float())         # [D]     readout whitening
        self.register_buffer("read_w", read_w.float())           # [D, k]
        self.register_buffer("white_mu", white_mu.float())       # [D]     region whitening
        self.register_buffer("white_w", white_w.float())         # [D, k2]
        self.centre = list(centre_regions)
        k, k2 = read_w.shape[1], white_w.shape[1]
        self.region_pos = nn.Parameter(torch.zeros(1, 1, n_regions, k2))
        self.attn_score = nn.Sequential(nn.Linear(k2, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.value = nn.Linear(k2, hidden)
        self.trunk = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.fix = nn.Linear(hidden, k)
        nn.init.zeros_(self.fix.weight)
        nn.init.zeros_(self.fix.bias)
        self.how = nn.Sequential(nn.Linear(hidden, mo_dim), nn.BatchNorm1d(mo_dim))
        self.predictor = TemporalPredictor(k + mo_dim, n_ctx, n_slots - n_ctx, depth=pred_depth, heads=4)
        self.n_slots, self.n_ctx, self.id_dim = n_slots, n_ctx, k
        nn.init.trunc_normal_(self.region_pos, std=0.02)

    def forward(self, tokens):
        """tokens [B, S, R, D] -> who [B, S, k], how [B, S, mo_dim]"""
        t = tokens.float()
        base = (t[:, :, self.centre].mean(dim=2) - self.read_mu) @ self.read_w      # frozen readout per step
        x = (t - self.white_mu) @ self.white_w + self.region_pos
        a = self.attn_score(x).squeeze(-1).softmax(dim=-1)
        h = self.trunk((a.unsqueeze(-1) * self.value(x)).sum(dim=2))                # [B, S, hidden]
        B, S, H = h.shape
        return base + self.fix(h), self.how(h.reshape(B * S, H)).view(B, S, -1)

    def predict(self, who, how):
        z = torch.cat([who, how], dim=2)
        return self.predictor(z[:, :self.n_ctx]), z[:, self.n_ctx:]

    @torch.no_grad()
    def fingerprint(self, tokens):
        who, _ = self(tokens)
        return who.mean(dim=1)


def head_from_checkpoint(ckpt, D, centre_regions=None):
    """Rebuild a trained head from a best_val.pt saved by train_vjepa_supervised.py / train_vjepa_head.py.
    The whitening buffers are restored from the checkpoint, so placeholder zeros are fine here."""
    a = ckpt["args"]
    k = a["white_dim"]
    z, zw = torch.zeros(D), torch.zeros(D, k)
    if a.get("head", "scratch") == "residual":
        head = ResidualVJEPAHead(z, zw, z, zw, centre_regions, hidden=a["hidden"], mo_dim=a["mo_dim"])
    else:
        head = VJEPAHead(z, zw, hidden=a["hidden"], id_dim=a["id_dim"], mo_dim=a["mo_dim"])
    head.load_state_dict(ckpt["head"])
    return head
