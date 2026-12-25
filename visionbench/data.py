"""CIFAR-10 loading and the leakage-free split.

The 50,000 official training images are split into train/validation. The
10,000 official test images are never used for any choice: they are scored
once, after model selection has finished.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
# Separate from data/ so an existing (possibly partial) archive is never overwritten.
DATA_DIR = Path(os.environ.get("VISIONBENCH_DATA", ROOT / "data" / "cifar10"))
FEATURE_DIR = ROOT / "data" / "visionbench-features"


def load_cifar10(train: bool, root: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 NHWC, labels int64). Downloads and md5-checks if absent."""
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=str(root), train=train, download=True)
    return ds.data, np.asarray(ds.targets, dtype=np.int64)


def stratified_split(labels: np.ndarray, val_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint (train_idx, val_idx) with an equal number of validation images per class."""
    classes = np.unique(labels)
    if val_size % len(classes):
        raise ValueError(f"val_size must be divisible by {len(classes)}")
    per_class = val_size // len(classes)
    rng = np.random.default_rng(seed)
    val = np.concatenate([
        rng.permutation(np.flatnonzero(labels == c))[:per_class] for c in classes
    ])
    val.sort()
    return np.setdiff1d(np.arange(len(labels)), val), val


def split_fingerprint(train_idx: np.ndarray, val_idx: np.ndarray) -> str:
    """Short hash recorded with each result so runs can prove they share a split."""
    digest = hashlib.sha256(train_idx.astype(np.int64).tobytes())
    digest.update(val_idx.astype(np.int64).tobytes())
    return digest.hexdigest()[:12]


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])
