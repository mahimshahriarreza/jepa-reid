"""
Prove SIGReg does its job before trusting it in training.

Part A: score hand-made "clouds" -- a perfect round cloud should score low,
        every kind of collapse or distortion should score high.
Part B: start from collapsed points and let SIGReg alone move them.
        If it works, the penalty drops and the cloud spreads out into a round shape.

Run from the project root (jepa-reid):
    python scripts/test_sigreg.py
"""

import torch

from jepa_reid.losses import SIGReg

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
sigreg = SIGReg().to(device)
N, K = 1024, 192  # 1024 embeddings of size 192 (ViT-Tiny's summary size)


def score(z, repeats=5):
    """Average over a few calls, since each call uses new random directions."""
    with torch.no_grad():
        return sum(sigreg(z).item() for _ in range(repeats)) / repeats


# ---------------------------------------------------------------- Part A
print("Part A: penalty for different clouds (lower = rounder)\n")
gauss = torch.randn(N, K, device=device)
cases = {
    "perfect round cloud N(0, I)       ": gauss,
    "full collapse (all identical)     ": torch.ones(N, K, device=device) * 0.5,
    "collapsed onto one line           ": torch.randn(N, 1, device=device) * torch.ones(1, K, device=device) / K ** 0.5,
    "squashed into 10 of 192 dimensions": torch.cat([torch.randn(N, 10, device=device),
                                                     torch.zeros(N, K - 10, device=device)], dim=1),
    "round but too small (x0.1)        ": gauss * 0.1,
    "round but too big (x3)            ": gauss * 3,
    "round but shifted off-centre (+2) ": gauss + 2,
}
results = {name.strip(): score(z) for name, z in cases.items()}
for name, z in cases.items():
    print(f"  {name}: {results[name.strip()]:10.3f}")

base = results["perfect round cloud N(0, I)"]
ok_a = all(v > 10 * base for k, v in results.items() if k != "perfect round cloud N(0, I)")
print(f"\n  Every distorted cloud scores >10x the round one: {'PASS' if ok_a else 'FAIL'}")

# ---------------------------------------------------------------- Part B
print("\nPart B: SIGReg alone repairs a collapsed cloud\n")
z = (torch.randn(N, K, device=device) * 0.01 + 1.0).requires_grad_()  # almost all identical
opt = torch.optim.Adam([z], lr=0.05)
for step in range(501):
    loss = sigreg(z)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        with torch.no_grad():
            print(f"  step {step:3d}: penalty {loss.item():10.3f}   "
                  f"mean {z.mean().item():+.2f} (target 0)   std {z.std().item():.2f} (target 1)")

final = score(z.detach())
ok_b = final < 10 * base
print(f"\n  Final penalty {final:.3f} vs round cloud {base:.3f}: {'PASS' if ok_b else 'FAIL'}")
print("\nALL TESTS PASSED" if ok_a and ok_b else "\nSOME TESTS FAILED")
