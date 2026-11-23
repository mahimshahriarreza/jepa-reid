"""
Person crops and a simple IoU tracker (numpy + OpenCV only, no GPU needed).

A detector gives person boxes per frame; the tracker links boxes across frames into "tracks", one per
person, collecting a crop of the person from every frame. A track = a tracklet, exactly what the
re-ID model was trained on (MARS tracklets are also a person cropped over consecutive frames).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

CROP_H, CROP_W = 128, 64          # the size of MARS crops in our cache (height x width)


def crop_person(frame, box, pad=0.05):
    """
    Cut a person out of a frame like MARS does: a box widened to MARS's 2:1 (height:width) shape,
    so the person isn't squashed, then resized to 128 x 64. Parts outside the frame are filled black.
    frame: RGB uint8 [H, W, 3]; box: (x1, y1, x2, y2) in pixels.
    """
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = (y2 - y1) * (1 + pad), (x2 - x1) * (1 + pad)
    if h < 2 * w:
        h = 2 * w
    else:
        w = h / 2
    X1, Y1 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X2, Y2 = int(round(cx + w / 2)), int(round(cy + h / 2))
    H, W = frame.shape[:2]
    out = np.zeros((max(1, Y2 - Y1), max(1, X2 - X1), 3), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = max(0, X1), max(0, Y1), min(W, X2), min(H, Y2)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - Y1:sy2 - Y1, sx1 - X1:sx2 - X1] = frame[sy1:sy2, sx1:sx2]
    return cv2.resize(out, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)


def iou_matrix(a, b):
    """IoU between boxes a [N, 4] and b [M, 4] -> [N, M]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    ix = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    iy = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


@dataclass
class Track:
    id: int
    box: np.ndarray                                   # last box
    last_seen: int                                    # step number of the last detection
    crops: list = field(default_factory=list)         # 128 x 64 RGB crops, oldest first
    hits: int = 0
    best_area: float = 0.0
    best_frame: np.ndarray = None                     # the frame where this person looked biggest (for display)
    best_box: np.ndarray = None
    fingerprint: np.ndarray = None                    # filled in by the model
    crops_at_fp: int = 0                              # how many crops the fingerprint was computed from

    def crop_array(self):
        return np.stack(self.crops)


class IoUTracker:
    """
    Links each new box to the existing track whose last box overlaps it most (greedy, IoU >= iou_thr).
    A track not seen for more than max_age steps is closed. keep_frames stores the frame where the
    person looked biggest (needed for display in video mode, not in live mode).
    """

    def __init__(self, iou_thr=0.3, max_age=8, max_crops=None, keep_frames=True, frame_max_side=960):
        self.iou_thr, self.max_age, self.max_crops = iou_thr, max_age, max_crops
        self.keep_frames, self.frame_max_side = keep_frames, frame_max_side
        self.tracks, self.next_id = [], 1

    def active(self, step):
        return [t for t in self.tracks if step - t.last_seen <= self.max_age]

    def update(self, boxes, frame, step):
        """boxes [N, 4] for this frame (RGB uint8). Returns the tracks matched or created this step."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        live = self.active(step)
        ious = iou_matrix([t.box for t in live], boxes)
        pairs = sorted(((ious[i, j], i, j) for i in range(len(live)) for j in range(len(boxes))), reverse=True)
        used_t, used_b, matched = set(), set(), {}
        for v, i, j in pairs:
            if v < self.iou_thr:
                break
            if i not in used_t and j not in used_b:
                used_t.add(i), used_b.add(j)
                matched[j] = live[i]
        out = []
        for j, box in enumerate(boxes):
            t = matched.get(j)
            if t is None:
                t = Track(id=self.next_id, box=box, last_seen=step)
                self.next_id += 1
                self.tracks.append(t)
            t.box, t.last_seen, t.hits = box, step, t.hits + 1
            t.crops.append(crop_person(frame, box))
            if self.max_crops and len(t.crops) > self.max_crops:
                del t.crops[0]
            area = (box[2] - box[0]) * (box[3] - box[1])
            if self.keep_frames and area > t.best_area:
                t.best_area, t.best_box = area, box.copy()
                s = min(1.0, self.frame_max_side / max(frame.shape[:2]))
                t.best_frame = frame if s == 1.0 else cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                t.best_box = box * s
            out.append(t)
        if not self.keep_frames:                       # live mode: forget closed tracks
            self.tracks = self.active(step)
        return out


def strip(crops, n=4, scale=2):
    """n crops side by side, enlarged, for display."""
    crops = np.asarray(crops)
    idx = np.linspace(0, len(crops) - 1, min(n, len(crops))).round().astype(int)
    img = np.concatenate([crops[i] for i in idx], axis=1)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def draw_box(img, box, label, colour, thick=3):
    """Box + label on an RGB image (in place)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y = max(th + 6, y1)
    cv2.rectangle(img, (x1, y - th - 6), (x1 + tw + 6, y), colour, -1)
    cv2.putText(img, label, (x1 + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img
