"""
Make random "views" of a batch of frames, entirely on the GPU.

Each image in the batch gets its own random crop, flip and colour change
(different for every image and every view), done for the whole batch at once.

A view = random crop (resized back to 128x64) + maybe flipped + colour jitter
         + maybe greyscale + normalisation.
  global views: big crops (30-100% of the frame) -> see most of the person
  local views:  small crops (10-40%)             -> zoom into a part (head, legs, ...)
The LeJEPA task: all views of one frame must get the same summary, so the network
must recognise "the same person" from a part, from a different crop, in different colours.
"""

import math

import torch
import torch.nn.functional as F

from .ilidsvid import MEAN, STD


def random_crop_flip(x, out_size, scale, ratio=(3 / 4, 4 / 3), flip_p=0.5, centre=1.0):
    """Per-image random resized crop + horizontal flip, via one affine warp.

    x: float [B, 3, H, W] in [0, 1].
    scale: range for the crop's share of the image area.
    ratio: range for the crop's shape relative to the frame's shape.
    centre: how far from the middle a crop's centre may wander, as a share of the
            allowed range (1.0 = anywhere, 0.5 = within the middle half). The person
            is in the middle of iLIDS-VID frames, so <1 keeps crops on the person.
    """
    B, dev = x.shape[0], x.device
    area = torch.empty(B, device=dev).uniform_(*scale)
    r = torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])).exp()
    w = (area * r).sqrt().clamp(max=1.0)        # crop width as a fraction of the frame
    h = (area / r).sqrt().clamp(max=1.0)        # crop height as a fraction of the frame
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w) * centre   # crop centre, kept inside the frame
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h) * centre
    flip = torch.where(torch.rand(B, device=dev) < flip_p, -1.0, 1.0)

    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = w * flip                   # negative = mirrored
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (B, 3, *out_size), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _grey(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def colour_jitter(x, brightness=0.4, contrast=0.4, saturation=0.2, p=0.8, grey_p=0.2, channel_gain=0.0):
    """Per-image random colour changes, so lighting differences don't change who it is.

    channel_gain: scale the red, green and blue channels by separate random factors in
                  [1 - g, 1 + g]. This mimics a camera's white balance / colour tint
                  (the main lighting difference between two cameras) without turning
                  one clothing colour into another, which a hue shift would do.
    grey_p:       chance of dropping colour entirely (forces shape/texture cues).
    """
    B, dev = x.shape[0], x.device

    def factor(strength, channels=1):
        return (1 + (torch.rand(B, channels, 1, 1, device=dev) * 2 - 1) * strength)

    y = x * factor(channel_gain, 3) if channel_gain > 0 else x
    y = y * factor(brightness)
    m = y.mean(dim=(1, 2, 3), keepdim=True)
    y = (y - m) * factor(contrast) + m
    g = _grey(y)
    y = ((y - g) * factor(saturation) + g).clamp(0, 1)

    apply = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    x = apply * y + (1 - apply) * x
    to_grey = (torch.rand(B, 1, 1, 1, device=dev) < grey_p).float()
    return to_grey * _grey(x).expand_as(x) + (1 - to_grey) * x


def normalise(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def swap_background(x, m, p=0.8, plain_p=0.3):
    """Paste each person onto a new background (EXP-B).

    x: float [B, 3, H, W] in [0, 1]; m: float [B, 1, H, W] person mask in [0, 1].
    With probability p per image, the background is replaced by either
      - another frame's scene from the batch, with THAT frame's person filled in with its
        average colour (so there are never two people), or
      - (with probability plain_p) a plain random colour.
    Called once per view, so every view of a frame gets a different background:
    background can no longer help the views agree -- only the person can.
    """
    B, dev = x.shape[0], x.device
    j = torch.randperm(B, device=dev)                      # donor frame for each image
    donor, dm = x[j], m[j]
    fill = donor.mean(dim=(2, 3), keepdim=True)
    scene = donor * (1 - dm) + fill * dm                   # donor background, its person blanked out
    plain = torch.rand(B, 3, 1, 1, device=dev).expand_as(x)
    use_plain = (torch.rand(B, 1, 1, 1, device=dev) < plain_p).float()
    bg = use_plain * plain + (1 - use_plain) * scene
    swapped = x * m + bg * (1 - m)                         # soft mask = smooth edges
    apply = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    return apply * swapped + (1 - apply) * x


def make_views(frames_u8, n_global=2, n_local=4, out_size=(128, 64),
               global_scale=(0.3, 1.0), local_scale=(0.1, 0.4), grey_p=0.2, channel_gain=0.0,
               centre=1.0, masks_u8=None, bg_swap_p=0.0):
    """uint8 [B, 3, H, W] -> float [n_global + n_local, B, 3, 128, 64] (global views first).
    masks_u8 / bg_swap_p: person masks and background-swap probability (EXP-B); off by default."""
    x = frames_u8.float() / 255.0
    m = masks_u8.float() / 255.0 if masks_u8 is not None else None
    views = []
    for i in range(n_global + n_local):
        scale = global_scale if i < n_global else local_scale
        v = swap_background(x, m, bg_swap_p) if bg_swap_p > 0 else x   # new background per view
        v = random_crop_flip(v, out_size, scale, centre=centre)
        v = colour_jitter(v, grey_p=grey_p, channel_gain=channel_gain)  # different for every view
        views.append(normalise(v))
    return torch.stack(views)


def augment_once(frames_u8, scale, masks_u8=None, bg_swap_p=0.0, out_size=(128, 64),
                 grey_p=0.2, channel_gain=0.0, centre=1.0, jitter_p=0.8, jitter_strength=1.0):
    """One augmented view per image (used by Temporal LeJEPA: every frame of a clip gets its
    own random background, crop, flip and colours). uint8 [N, 3, H, W] -> float [N, 3, 128, 64]."""
    x = frames_u8.float() / 255.0
    if bg_swap_p > 0 and masks_u8 is not None:
        x = swap_background(x, masks_u8.float() / 255.0, bg_swap_p)
    x = random_crop_flip(x, out_size, scale, centre=centre)
    k = jitter_strength          # 0 = keep brightness/contrast/saturation; the channel gain (camera tint) still applies
    x = colour_jitter(x, brightness=0.4 * k, contrast=0.4 * k, saturation=0.2 * k, p=jitter_p, grey_p=grey_p,
                      channel_gain=channel_gain)
    return normalise(x)


def to_model_input(frames_u8):
    """Test mode: no augmentation, just scale to [0, 1] and normalise."""
    return normalise(frames_u8.float() / 255.0)
