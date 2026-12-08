"""Loading the rock-paper-scissors image dataset.

The images come from the public *rps-cv* dataset by Julien de la
Bruère-Terreault (2,188 RGB images, 300x200 px, green background,
CC BY-SA 4.0). See the README for download instructions.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from .paths import DATA_DIR

CLASSES = ["rock", "paper", "scissors"]


def list_images(root: Path | str = DATA_DIR) -> tuple[list[Path], np.ndarray]:
    """Return sorted image paths and integer labels (index into CLASSES)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset not found at {root}. Run `python scripts/0_download_data.py` "
            "or see the README."
        )
    paths, labels = [], []
    for k, cls in enumerate(CLASSES):
        for fn in sorted(os.listdir(root / cls)):
            if fn.lower().endswith(".png"):
                paths.append(root / cls / fn)
                labels.append(k)
    return paths, np.array(labels)


def load_dataset(root: Path | str = DATA_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load every image into memory.

    Returns (images, labels, names) where images is uint8 (N, 200, 300, 3) in
    BGR order (OpenCV convention), labels are ints and names are file names.
    """
    paths, labels = list_images(root)
    images = np.stack([cv2.imread(str(p)) for p in paths])
    return images, labels, [p.name for p in paths]


def split_indices(labels: np.ndarray, seed: int, test_size: float = 0.2):
    """Stratified train/test split, shared by every method for a given seed."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(sss.split(np.zeros(len(labels)), labels))
    return train, test


def subsample_per_class(train_idx: np.ndarray, labels: np.ndarray, n_per_class: int, seed: int):
    """Take n_per_class training images of each class (for learning curves)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(len(CLASSES)):
        idx = train_idx[labels[train_idx] == k]
        out.append(rng.choice(idx, size=min(n_per_class, len(idx)), replace=False))
    return np.sort(np.concatenate(out))
