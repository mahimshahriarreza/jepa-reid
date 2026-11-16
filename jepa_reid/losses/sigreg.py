"""
SIGReg: Sketched Isotropic Gaussian Regularization (Balestriero & LeCun, LeJEPA, 2025).

Goal: push a batch of embeddings z [N, K] towards an isotropic Gaussian
("a round cloud": every direction looks like a standard bell curve N(0, 1)).

How:
  1. Pick M random unit directions ("sketching").
  2. Project the embeddings onto each direction -> M one-dimensional "shadows".
  3. For each shadow, measure how far it is from N(0, 1) with the Epps-Pulley test.
  4. Average over directions.
Cramer-Wold theorem: if every 1-D projection is N(0, 1), the whole distribution is
the isotropic Gaussian. So enough random directions cover it.

Epps-Pulley test: compare the shadow's empirical characteristic function
    ecf(t) = mean_n exp(i * t * x_n) = mean cos(t x) + i * mean sin(t x)
with the characteristic function of N(0, 1), phi(t) = exp(-t^2 / 2),
over a grid of t values, and integrate the squared difference.
It has bounded loss and gradients, which keeps training stable.

Implementation follows the reference LeJEPA code (stable_pretraining library):
17 points on t in [0, 3], trapezoid weights times phi(t), statistic scaled by N,
1024 random directions, fresh directions every call.
"""

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    def __init__(self, num_slices=1024, t_max=3.0, n_points=17):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0, t_max, n_points)
        dt = t_max / (n_points - 1)
        # Trapezoid rule over [0, t_max], doubled because the integral over [-t_max, t_max]
        # is symmetric. Endpoints count once, interior points twice.
        w = torch.full((n_points,), 2 * dt)
        w[0] = dt
        w[-1] = dt
        phi = torch.exp(-0.5 * t ** 2)       # characteristic function of N(0, 1)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)

    def forward(self, z):
        """z: [N, K] embeddings -> scalar penalty (0 = perfect isotropic Gaussian)."""
        z = z.float()  # do the statistics in full precision
        N, K = z.shape

        # 1. Random unit directions, fresh every call (so the network can't
        #    "fool" a fixed set of directions).
        A = torch.randn(K, self.num_slices, device=z.device)
        A = A / A.norm(dim=0, keepdim=True)

        # 2. Shadows: every embedding projected on every direction -> [N, M]
        proj = z @ A

        # 3. Epps-Pulley per direction
        xt = proj.unsqueeze(-1) * self.t                     # [N, M, P]
        cos_mean = torch.cos(xt).mean(dim=0)                 # [M, P]  real part of ecf
        sin_mean = torch.sin(xt).mean(dim=0)                 # [M, P]  imaginary part
        err = (cos_mean - self.phi) ** 2 + sin_mean ** 2     # |ecf(t) - phi(t)|^2
        stat = (err * self.weights).sum(dim=-1) * N          # [M]

        # 4. Average over directions
        return stat.mean()
