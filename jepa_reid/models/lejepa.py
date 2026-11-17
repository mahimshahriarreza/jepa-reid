"""
LeJEPA (image version) = encoder + projector + (invariance loss + SIGReg).

encoder:   the ViT -> one summary per view [D]          (kept and used for re-ID)
projector: small MLP -> the space where the loss is computed [K]  (thrown away after training)

Loss for a batch of V views of B frames, projections z [V, B, K]:
  centre    = mean of the GLOBAL views' projections, per frame
  invariance = mean squared distance of EVERY view (global and local) to that centre
               -> "all views of the same frame must agree"
  SIGReg    = how far all projections are from an isotropic Gaussian
               -> "but summaries of different frames must stay spread out" (no collapse)
  loss = (1 - lam) * invariance + lam * SIGReg        (the LeJEPA paper's form)
No teacher network, no stop-gradient: SIGReg alone prevents collapse.

Why a projector: the loss squeezes its input hard (towards the centre and towards a
Gaussian). A separate head absorbs that pressure, so the encoder's own summary keeps
more general information. The reference LeJEPA code does the same.
"""

import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, in_dim, hidden=1024, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class LeJEPA(nn.Module):
    def __init__(self, encoder, proj_hidden=1024, proj_dim=256):
        super().__init__()
        self.encoder = encoder
        self.projector = Projector(encoder.dim, proj_hidden, proj_dim)

    def forward(self, views):
        """views [V, B, 3, H, W] -> (summaries [V, B, D], projections [V, B, K])"""
        V, B = views.shape[:2]
        emb = self.encoder(views.flatten(0, 1))
        z = self.projector(emb)
        return emb.view(V, B, -1), z.view(V, B, -1)


def lejepa_loss(z, n_global, sigreg, lam):
    z = z.float()
    centre = z[:n_global].mean(dim=0)                 # [B, K]
    invariance = (z - centre).pow(2).mean()
    reg = sigreg(z.flatten(0, 1))                     # all views of all frames together
    loss = (1 - lam) * invariance + lam * reg
    return loss, invariance, reg
