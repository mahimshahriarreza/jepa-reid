"""
Person masks with a pretrained segmentation model (DeepLabV3-ResNet50, torchvision, COCO with
the 21 Pascal VOC categories; class 15 = person). Trained with labels on COCO, not re-ID data.
Frames are enlarged before segmenting because the model was trained on much larger images.
"""

import torch
import torch.nn.functional as F

from .gpu_augment import normalise

PERSON = 15


def load_segmenter(device):
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
    return deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1).to(device).eval()


@torch.no_grad()
def person_masks(model, frames_u8, scale=4):
    """uint8 [B, 3, H, W] on the GPU -> uint8 [B, 1, H, W] soft masks (0 background ... 255 person)."""
    H, W = frames_u8.shape[-2:]
    x = F.interpolate(frames_u8.float() / 255.0, size=(H * scale, W * scale), mode="bilinear", align_corners=False)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(normalise(x))["out"]
    p = logits.float().softmax(dim=1)[:, PERSON:PERSON + 1]
    p = F.interpolate(p, size=(H, W), mode="area")
    return (p * 255).round().to(torch.uint8)
