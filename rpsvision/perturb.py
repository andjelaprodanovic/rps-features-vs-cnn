"""Test-time image perturbations used in the robustness study.

Every perturbation keeps the green background: geometric transforms fill the
pixels they uncover with the image's own background colour (the median of the
left-most columns, which never contain the hand), so the chroma-key
segmentation is tested on the hand, not on black corners.
"""

from __future__ import annotations

import cv2
import numpy as np


def brightness(img, factor):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def color_cast(img, warmth):
    """White-balance shift: scale red up and blue down (warmth > 0) or the reverse."""
    out = img.astype(np.float32)
    out[..., 2] *= 1 + warmth
    out[..., 0] *= 1 - warmth
    return np.clip(out, 0, 255).astype(np.uint8)


def _background(img):
    return tuple(int(v) for v in np.median(img[:, :8].reshape(-1, 3), axis=0))


def rotate(img, degrees):
    if degrees == 0:
        return img.copy()
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_background(img))


def zoom_out(img, scale):
    """Hand appears smaller (scale < 1), as if further from the camera."""
    if scale == 1.0:
        return img.copy()
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w, h / 2), 0, scale)  # anchored at the right edge, where the arm enters
    # Replicating the border fills the uncovered strips with background on the
    # top, bottom and left, and keeps the arm attached to the right edge.
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def mirror(img, _=None):
    """Hand entering from the left instead of the right."""
    return img[:, ::-1].copy()


def noise(img, sigma, seed=0):
    if sigma == 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def blur(img, sigma):
    if sigma == 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), sigma)


# name -> (function, list of severities, label of the severity axis)
PERTURBATIONS = {
    "Brightness": (brightness, [0.4, 0.6, 0.8, 1.0, 1.2, 1.4], "intensity factor"),
    "Colour cast": (color_cast, [-0.3, -0.15, 0.0, 0.15, 0.3], "warmth"),
    "Rotation": (rotate, [0, 15, 30, 45, 90], "degrees"),
    "Zoom out": (zoom_out, [1.0, 0.85, 0.7, 0.55], "scale"),
    "Gaussian noise": (noise, [0, 10, 20, 35], "sigma (0-255 scale)"),
    "Blur": (blur, [0, 1, 2, 4], "sigma (px)"),
    "Mirror": (mirror, [0, 1], "mirrored"),
}


def apply(images: np.ndarray, name: str, severity) -> np.ndarray:
    fn = PERTURBATIONS[name][0]
    if name == "Mirror":
        return images.copy() if severity == 0 else np.stack([mirror(im) for im in images])
    return np.stack([fn(im, severity) for im in images])
