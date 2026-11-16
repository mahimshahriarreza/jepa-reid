"""
Sanity-check the ViT: shapes, size, speed and GPU memory -- before any training.

Run from the project root (jepa-reid):
    python scripts/check_model.py
"""

import time

import torch

from jepa_reid.data import ClipDataset, build_clips, load_split
from jepa_reid.models import clip_fingerprint, vit_small, vit_tiny


def measure(name, model, device, batch=256, steps=10):
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch, 3, 128, 64, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Mixed precision (bfloat16): the RTX 4080 does maths much faster in 16-bit,
    # with almost no loss of accuracy. Standard for training transformers.
    def step():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x)
        loss = out.float().pow(2).mean()  # dummy loss, just to run a full training step
        opt.zero_grad()
        loss.backward()
        opt.step()
        return out

    out = step()  # warm-up (first step is always slow)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    per_step = (time.time() - start) / steps

    print(f"{name}: {n_params / 1e6:.1f} M parameters, output {tuple(out.shape)}")
    print(f"  training step with {batch} frames: {per_step * 1000:.0f} ms "
          f"(~{batch / per_step:.0f} frames/s), peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def main():
    assert torch.cuda.is_available(), "No GPU found -- check the PyTorch install"
    device = "cuda"

    # 1. Shapes with real data: one clip -> 16 frame summaries -> 1 fingerprint
    model = vit_tiny().to(device).eval()
    _, test_people = load_split("data/ilids-vid", 0)
    clip, label, cam = ClipDataset(build_clips("data/ilids-vid", test_people[:2]), train=False)[0]
    clips = clip.unsqueeze(0).to(device)                         # [1, 16, 3, 128, 64]
    with torch.no_grad():
        summary, patches = model(clips[0], return_patches=True)  # the 16 frames as a batch
        fp = clip_fingerprint(model, clips)
    print("Real clip:", tuple(clips.shape))
    print(f"  per-frame summaries {tuple(summary.shape)}, patch tokens {tuple(patches.shape)}")
    print(f"  clip fingerprint {tuple(fp.shape)}\n")

    # 2. Size, speed, memory for both sizes
    measure("ViT-Tiny", vit_tiny().to(device), device)
    measure("ViT-Small", vit_small().to(device), device)


if __name__ == "__main__":
    main()
