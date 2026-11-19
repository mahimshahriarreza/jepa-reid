"""
Frozen V-JEPA 2.1 encoder: loading, and turning a clip into a small grid of region tokens.

A 16-frame clip at 256x128 gives 1024 output tokens = 8 time steps x 16 rows x 8 columns
(16x16-pixel patches, 2 frames per time step). We average them into 12 regions per time step:
4 rows (roughly head/shoulders, torso, hips, legs) x 3 columns (left edge = patch columns 0-1,
CENTRE = columns 2-5, right edge = columns 6-7) -> [8 time steps, 12 regions, D].
The centre column is where the person is; the edges are mostly background. Keeping them as
separate regions lets a head learn to focus on the person.
"""

import torch

MODELS = {
    "base": ("vjepa2_1_vit_base_384", "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"),
    "large": ("vjepa2_1_vit_large_384", "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"),
}
CLIP_FRAMES = 16
CLIP_SIZE = (256, 128)
TOKEN_GRID = (8, 16, 8)       # time steps, rows, columns
REGION_ROWS = 4
REGION_COLS = [(0, 2), (2, 6), (6, 8)]   # patch-column ranges: left edge, centre, right edge
N_SLOTS = TOKEN_GRID[0]
N_REGIONS = REGION_ROWS * len(REGION_COLS)
CENTRE_REGIONS = [r * len(REGION_COLS) + 1 for r in range(REGION_ROWS)]   # the centre column, all rows


def token_dir(root, size):
    """Folder for saved tokens; the region count is in the name, so token files from a different
    region layout are never mixed up."""
    from pathlib import Path
    return Path(root) / "cache" / f"vjepa_{size}_r{N_REGIONS}"


def load_vjepa(size, device):
    hub_name, url = MODELS[size]
    out = torch.hub.load("facebookresearch/vjepa2", hub_name, pretrained=False, trust_repo=True)
    encoder = out[0] if isinstance(out, (tuple, list)) else out          # hub returns (encoder, predictor)
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu")
    key = "ema_encoder" if "ema_encoder" in state else "target_encoder"
    weights = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state[key].items()}
    missing, unexpected = encoder.load_state_dict(weights, strict=False)
    if missing:
        raise RuntimeError(f"V-JEPA weights incomplete: {len(missing)} missing keys, e.g. {missing[:5]}")
    print(f"Loaded {hub_name}: {sum(p.numel() for p in encoder.parameters()) / 1e6:.0f}M parameters "
          f"(0 missing / {len(unexpected)} unexpected keys)")
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder.to(device).eval()


def pool_regions(tok):
    """Encoder output tokens [B, 1024, D] -> region tokens [B, 8 slots, 12 regions, D] (float32, differentiable)."""
    B, N, D = tok.shape
    t, h, w = TOKEN_GRID
    if N != t * h * w:
        raise RuntimeError(f"expected {t * h * w} tokens per clip, got {N} -- check the clip size")
    rows = tok.float().view(B, t, REGION_ROWS, h // REGION_ROWS, w, D).mean(dim=3)   # [B, t, 4, w, D]
    cols = [rows[:, :, :, a:b].mean(dim=3) for a, b in REGION_COLS]                    # 3 x [B, t, 4, D]
    return torch.stack(cols, dim=3).reshape(B, t, N_REGIONS, D)                        # row-major: row * 3 + col


def encode_regions(encoder, clips):
    """clips: normalised float [B, 3, T=16, 256, 128] -> region tokens float32 [B, 8, 12, D].
    Gradients flow into any encoder parameters that have requires_grad=True (used for fine-tuning)."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        tok = encoder(clips)
    if isinstance(tok, (list, tuple)):
        tok = tok[-1]
    return pool_regions(tok)


@torch.no_grad()
def region_tokens(encoder, clips):
    """Frozen encoder: clips [B, 3, 16, 256, 128] -> region tokens float16 [B, 8 slots, 12 regions, D]."""
    return encode_regions(encoder, clips).half()
