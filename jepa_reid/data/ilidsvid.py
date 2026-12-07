"""
iLIDS-VID data loading.

Three pieces:
  1. load_split()   -> which people are for training and which for testing
  2. build_clips()  -> a list of clips: (frame paths, person label, camera)
  3. ClipDataset    -> turns one clip into a tensor of 16 frames for the model
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image

SEQ_DIR = Path("i-LIDS-VID") / "sequences"
SPLIT_FILE = Path("train-test people splits") / "train_test_splits_ilidsvid.mat"


# ----------------------------------------------------------------------------
# 1. Train / test split
# ----------------------------------------------------------------------------
def load_split(root, split_idx=0):
    """Return (train_people, test_people) as lists of folder names like 'person001'.

    The official .mat file holds 10 random orderings of the 300 people.
    Each number is a 1-based POSITION in the sorted list of person folders
    (not the number in the folder name -- some numbers like 011 don't exist).
    The standard protocol: first half = training people, second half = test people.
    """
    from scipy.io import loadmat

    root = Path(root)
    people = sorted(p.name for p in (root / SEQ_DIR / "cam1").iterdir() if p.is_dir())
    order = loadmat(root / SPLIT_FILE)["ls_set"][split_idx]  # shape (300,)
    assert len(order) == len(people), "split file and folders disagree on number of people"

    half = len(order) // 2
    train = sorted(people[i - 1] for i in order[:half])  # -1: file is 1-based, Python is 0-based
    test = sorted(people[i - 1] for i in order[half:])
    assert not set(train) & set(test), "a person is in both train and test!"
    return train, test


# ----------------------------------------------------------------------------
# 2. Clips
# ----------------------------------------------------------------------------
def build_clips(root, people, relabel=False):
    """Return a list of (frame_paths, label, camera_index) -- one entry per clip.

    relabel=True turns person names into 0, 1, 2, ... (needed later if we train
    with identity labels, because a classifier wants labels without gaps).
    Otherwise the label is the original person number, e.g. 'person001' -> 1.
    """
    root = Path(root)
    label_of = {p: i for i, p in enumerate(sorted(people))}
    clips = []
    for cam_idx, cam in enumerate(["cam1", "cam2"]):
        for person in sorted(people):
            frames = sorted((root / SEQ_DIR / cam / person).glob("*.png"))  # .png only: skips .DS_Store
            label = label_of[person] if relabel else int(person.replace("person", ""))
            clips.append((frames, label, cam_idx))
    return clips


# ----------------------------------------------------------------------------
# 3. Frame selection (which 16 frames to use from a clip)
# ----------------------------------------------------------------------------
def pick_frames(num_available, num_frames, mode):
    """Return a list of frame indices.

    'random' (training): a run of consecutive frames starting at a random point.
                         Consecutive matters: our model will predict the future,
                         so the frames must be in order with no gaps.
    'even'   (testing):  frames spread evenly from the start to the end of the clip,
                         always the same -> test scores are repeatable.
    """
    if num_available < num_frames:  # too short: repeat the last frame (doesn't happen in iLIDS-VID)
        return list(range(num_available)) + [num_available - 1] * (num_frames - num_available)
    if mode == "random":
        start = random.randint(0, num_available - num_frames)
        return list(range(start, start + num_frames))
    if mode == "even":
        return np.linspace(0, num_available - 1, num_frames).round().astype(int).tolist()
    raise ValueError(f"unknown mode: {mode}")


# ----------------------------------------------------------------------------
# PyTorch Dataset
# ----------------------------------------------------------------------------
# Standard ImageNet colour statistics: shifts pixel values so they're centred near 0,
# which makes training more stable. Widely used even for models trained from scratch.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ClipDataset:
    """Returns (clip_tensor [T, 3, H, W], label, camera) for one clip.

    train=True  -> random window + random horizontal flip (same flip for all frames)
    train=False -> evenly spaced frames, no flip
    """

    def __init__(self, clips, num_frames=16, train=True, flip_prob=0.5):
        self.clips = clips
        self.num_frames = num_frames
        self.train = train
        self.flip_prob = flip_prob

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        import torch

        frames, label, cam = self.clips[idx]
        idxs = pick_frames(len(frames), self.num_frames, "random" if self.train else "even")
        flip = self.train and random.random() < self.flip_prob  # decided ONCE per clip

        imgs = []
        for i in idxs:
            img = np.asarray(Image.open(frames[i]).convert("RGB"), dtype=np.float32) / 255.0  # H, W, 3 in [0,1]
            if flip:
                img = img[:, ::-1]  # mirror left-right
            imgs.append(img)

        x = torch.from_numpy(np.stack(imgs).copy())  # [T, H, W, 3]
        x = x.permute(0, 3, 1, 2)                     # [T, 3, H, W]  (PyTorch's preferred order)
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        x = (x - mean) / std
        return x, label, cam
