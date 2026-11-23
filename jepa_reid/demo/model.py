"""
The trained re-ID model for the demo: fine-tuned V-JEPA 2.1 ViT-B + head (outputs/runs/vjepa_ft4),
plus the person detector (torchvision Faster R-CNN, COCO-pretrained: downloaded once, ~170 MB).
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa_reid.data.clip_augment import plain_clips
from jepa_reid.models.vjepa import CENTRE_REGIONS, CLIP_FRAMES, encode_regions, load_vjepa
from jepa_reid.models.vjepa_head import head_from_checkpoint


class ReIDModel:
    """Tracklet crops -> unit-length fingerprints (compare with a dot product = cosine similarity)."""

    def __init__(self, run_dir="outputs/runs/vjepa_ft4", device="cuda"):
        run_dir = Path(run_dir)
        ck = torch.load(run_dir / "best_val.pt", map_location="cpu")
        a = ck["args"]
        init = torch.load(Path("outputs/runs") / a["init_run"] / "best_val.pt", map_location="cpu")
        self.encoder = load_vjepa(a.get("size", "base"), device)
        missing, unexpected = self.encoder.load_state_dict(ck["encoder_trainable"], strict=False)
        if unexpected or any(k in missing for k in ck["encoder_trainable"]):
            raise RuntimeError(f"fine-tuned weights don't fit the encoder: unexpected={unexpected[:3]}")
        self.encoder.eval()
        D = init["head"]["white_mu"].shape[0]
        self.head = head_from_checkpoint(init, D, CENTRE_REGIONS)
        self.head.load_state_dict(ck["head"])
        self.head = self.head.to(device).eval()
        self.device = device
        print(f"Re-ID model: {run_dir.name} (epoch {ck['epoch']}), V-JEPA {a.get('size', 'base')} "
              f"with last {a['train_blocks']} blocks fine-tuned")

    @torch.no_grad()
    def fingerprints(self, tracklets, chunk=32):
        """tracklets: list of uint8 arrays [n_i, 128, 64, 3] (RGB crops). Any n_i >= 1: 16 frames are
        picked evenly (repeating frames for short tracklets), as at training time."""
        out = []
        for i in range(0, len(tracklets), chunk):
            clips = []
            for crops in tracklets[i:i + chunk]:
                idx = np.linspace(0, len(crops) - 1, CLIP_FRAMES).round().astype(int)
                clips.append(np.asarray(crops)[idx])
            x = torch.from_numpy(np.stack(clips)).to(self.device).permute(0, 1, 4, 2, 3).contiguous()
            f = self.head.fingerprint(encode_regions(self.encoder, plain_clips(x)))
            out.append(F.normalize(f.float(), dim=1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, self.head.id_dim), np.float32)


class PersonDetector:
    """COCO Faster R-CNN; returns person boxes (x1, y1, x2, y2) in the original frame's pixels."""

    def __init__(self, device="cuda", score_thr=0.7, min_height=48):
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        # min_size/max_size: the detector's own internal resize (default 800-1333 px is slow for live video)
        self.model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                                min_size=544, max_size=960).to(device).eval()
        self.device, self.score_thr, self.min_height = device, score_thr, min_height

    @torch.no_grad()
    def detect(self, frames, max_side=800):
        """frames: list of RGB uint8 [H, W, 3] -> list of [N_i, 4] float arrays."""
        if not frames:
            return []
        scales, ins = [], []
        for fr in frames:
            s = min(1.0, max_side / max(fr.shape[:2]))
            t = torch.from_numpy(np.ascontiguousarray(fr)).to(self.device).permute(2, 0, 1).float() / 255
            if s < 1.0:
                t = F.interpolate(t[None], scale_factor=s, mode="bilinear", align_corners=False)[0]
            scales.append(s)
            ins.append(t)
        outs = self.model(ins)
        res = []
        for o, s in zip(outs, scales):
            keep = (o["labels"] == 1) & (o["scores"] >= self.score_thr)
            b = (o["boxes"][keep] / s).cpu().numpy()
            res.append(b[(b[:, 3] - b[:, 1]) >= self.min_height])
        return res
