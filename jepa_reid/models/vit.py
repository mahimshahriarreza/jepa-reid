"""
A small Vision Transformer (ViT) for 128x64 person frames.

frame [3, 128, 64]
  -> cut into 8x8 patches            -> 16 x 8 = 128 patches
  -> each patch becomes a token      -> [128, dim]
  -> add a CLS "summary" token       -> [129, dim]
  -> add position information
  -> 12 attention blocks (every token looks at every other token)
  -> CLS output = the frame's summary [dim]
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Cut the image into patches and turn each patch into a token.

    A convolution with kernel = stride = patch size does exactly that:
    it looks at each 8x8 square once, with no overlap.
    """

    def __init__(self, img_size=(128, 64), patch_size=8, in_chans=3, dim=192):
        super().__init__()
        self.grid = (img_size[0] // patch_size, img_size[1] // patch_size)  # (16, 8)
        self.num_patches = self.grid[0] * self.grid[1]                      # 128
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                      # [B, 3, 128, 64]
        x = self.proj(x)                       # [B, dim, 16, 8]
        return x.flatten(2).transpose(1, 2)    # [B, 128, dim]


class Attention(nn.Module):
    """Each token decides how much to 'look at' every other token."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)  # query, key, value for every token
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):                                       # [B, N, dim]
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)          # each [B, heads, N, C/heads]
        x = F.scaled_dot_product_attention(q, k, v)             # fast fused attention
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    """One transformer layer: attention, then a small per-token MLP.
    The 'x + ...' (residual connection) lets each layer add to what came before
    instead of replacing it, which keeps deep networks trainable."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    def __init__(self, img_size=(128, 64), patch_size=8, dim=192, depth=12, num_heads=3):
        super().__init__()
        self.dim = dim
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, dim)
        n = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))  # learned "where am I" tags
        self.blocks = nn.ModuleList([Block(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.grad_ckpt = False     # True: recompute each block's activations during backward (less GPU memory, ~30% slower)
        self._init_weights()

    def _init_weights(self):
        # Small random starting values: the standard recipe for ViTs.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, return_patches=False):
        """x: [B, 3, 128, 64] -> summary [B, dim]  (and patch tokens [B, 128, dim] if asked)."""
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.norm(x)
        if return_patches:
            return x[:, 0], x[:, 1:]
        return x[:, 0]


def vit_tiny(**kw):
    return ViT(dim=192, depth=12, num_heads=3, **kw)


def vit_small(**kw):
    return ViT(dim=384, depth=12, num_heads=6, **kw)


def clip_fingerprint(encoder, clips):
    """[B, T, 3, H, W] -> [B, dim]: summarise every frame, then average over time."""
    B, T = clips.shape[:2]
    per_frame = encoder(clips.flatten(0, 1))     # [B*T, dim]
    return per_frame.reshape(B, T, -1).mean(dim=1)
