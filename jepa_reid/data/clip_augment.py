"""
Clip-consistent augmentation for a VIDEO model (V-JEPA): every frame of a clip gets the SAME
crop, flip, colour change and replacement background, so the clip still looks like a real video
(a flickering clip would be unlike anything V-JEPA was trained on). Different clips -- and
different versions of the same clip -- get different random choices.

Input frames are uint8 [B, T, 3, H, W] (128x64 or full 256x128); output is a normalised float video
[B, 3, T, 256, 128], the layout V-JEPA expects. Cropping and enlarging happen in one step.
"""

import math

import torch
import torch.nn.functional as F

from .ilidsvid import MEAN, STD


def _normalise(x):  # x [B, T, 3, H, W] in [0, 1]
    mean = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 1, 3, 1, 1)
    return (x - mean) / std


def plain_clips(frames_u8, out_size=(256, 128)):
    """No augmentation: enlarge and normalise. [B, T, 3, H, W] uint8 -> [B, 3, T, h, w]."""
    B, T = frames_u8.shape[:2]
    x = frames_u8.flatten(0, 1).float() / 255.0
    x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
    return _normalise(x.view(B, T, 3, *out_size)).permute(0, 2, 1, 3, 4).contiguous()


def augment_clips(frames_u8, masks_u8=None, out_size=(256, 128), scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3),
                  centre=0.5, flip_p=0.5, channel_gain=0.2, brightness=0.4, contrast=0.4, saturation=0.2,
                  jitter_p=0.8, grey_p=0.2, bg_swap_p=0.8, plain_p=0.3, erase_p=0.0, erase_area=(0.02, 0.33)):
    """erase_p: chance of random erasing (Zhong et al. 2020): one random rectangle of the clip is filled
    with noise, in the same place in every frame -- simulates occlusion, forces the model to use the
    whole body instead of one cue."""
    B, T = frames_u8.shape[:2]
    dev = frames_u8.device
    x = frames_u8.float() / 255.0                                         # [B, T, 3, H, W]

    def per_clip(*shape):
        return torch.rand(B, *shape, device=dev)

    # 1. Background swap (same donor clip for every frame -> the new background moves naturally)
    if bg_swap_p > 0 and masks_u8 is not None:
        m = masks_u8.float() / 255.0                                      # [B, T, 1, h, w]
        if m.shape[-2:] != x.shape[-2:]:                                  # 128x64 masks for 256x128 frames
            m = F.interpolate(m.flatten(0, 1), size=x.shape[-2:], mode="bilinear",
                              align_corners=False).view(B, T, 1, *x.shape[-2:])
        j = torch.randperm(B, device=dev)
        donor, dm = x[j], m[j]
        fill = donor.mean(dim=(1, 3, 4), keepdim=True)                    # donor's average colour
        scene = donor * (1 - dm) + fill * dm                              # donor background, its person blanked
        plain = per_clip(1, 3, 1, 1)
        bg = torch.where(per_clip(1, 1, 1, 1) < plain_p, plain.expand_as(x), scene)
        swapped = x * m + bg * (1 - m)
        x = torch.where(per_clip(1, 1, 1, 1) < bg_swap_p, swapped, x)

    # 2. Crop + flip + enlarge, same for all frames of a clip
    area = torch.empty(B, device=dev).uniform_(*scale)
    r = torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])).exp()
    w = (area * r).sqrt().clamp(max=1.0)
    h = (area / r).sqrt().clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w) * centre
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h) * centre
    flip = torch.where(torch.rand(B, device=dev) < flip_p, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    theta = theta.repeat_interleave(T, dim=0)                             # one per frame, same within a clip
    grid = F.affine_grid(theta, (B * T, 3, *out_size), align_corners=False)
    x = F.grid_sample(x.flatten(0, 1), grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = x.view(B, T, 3, *out_size)

    # 3. Colour: camera-tint channel gains, brightness, contrast, saturation; sometimes greyscale
    def factor(strength, channels=1):
        return 1 + (per_clip(1, channels, 1, 1) * 2 - 1) * strength

    def grey(v):
        return 0.299 * v[:, :, 0:1] + 0.587 * v[:, :, 1:2] + 0.114 * v[:, :, 2:3]

    y = x * factor(channel_gain, 3) * factor(brightness)
    mean = y.mean(dim=(2, 3, 4), keepdim=True)
    y = (y - mean) * factor(contrast) + mean
    g = grey(y)
    y = ((y - g) * factor(saturation) + g).clamp(0, 1)
    x = torch.where(per_clip(1, 1, 1, 1) < jitter_p, y, x)
    x = torch.where(per_clip(1, 1, 1, 1) < grey_p, grey(x).expand_as(x), x)

    # 4. Random erasing: one rectangle per clip, same place in all frames, filled with noise
    if erase_p > 0:
        Hh, Ww = out_size
        a = torch.empty(B, device=dev).uniform_(*erase_area)
        rr = torch.empty(B, device=dev).uniform_(math.log(0.3), math.log(3.3)).exp()
        eh = (a * rr).sqrt().clamp(max=1.0) * Hh
        ew = (a / rr).sqrt().clamp(max=1.0) * Ww
        y0 = torch.rand(B, device=dev) * (Hh - eh)
        x0 = torch.rand(B, device=dev) * (Ww - ew)
        ys = torch.arange(Hh, device=dev).view(1, Hh, 1)
        xs = torch.arange(Ww, device=dev).view(1, 1, Ww)
        box = ((ys >= y0.view(B, 1, 1)) & (ys < (y0 + eh).view(B, 1, 1)) &
               (xs >= x0.view(B, 1, 1)) & (xs < (x0 + ew).view(B, 1, 1)))           # [B, H, W]
        box = box & (torch.rand(B, 1, 1, device=dev) < erase_p)
        noise = torch.rand(B, 1, 3, Hh, Ww, device=dev).expand(B, T, 3, Hh, Ww)
        x = torch.where(box.view(B, 1, 1, Hh, Ww), noise, x)

    return _normalise(x).permute(0, 2, 1, 3, 4).contiguous()             # [B, 3, T, h, w]
