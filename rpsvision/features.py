"""Scale- and position-invariant shape features of the segmented hand.

Original three features (from the course project):
    solidity       s = A / A_hull
    defect_depth   d = (deepest convexity defect) / (bounding-box diagonal)
    inscribed      r = pi R^2 / A, R = radius of the largest inscribed circle

Added features:
    extent         A / A_bbox (area of the mask over its bounding box)
    eccentricity   of the ellipse with the same second moments
    axis_ratio     major / minor axis of that ellipse
    n_defects      number of convexity defects deeper than 4% of the bbox
                   diagonal (a rough count of gaps between extended fingers)
    perim_ratio    perimeter^2 / (4 pi A), i.e. inverse circularity
"""

from __future__ import annotations

import cv2
import numpy as np

from .segmentation import segment_hand

ORIGINAL_FEATURES = ["solidity", "defect_depth", "inscribed"]
FEATURES = ORIGINAL_FEATURES + ["extent", "eccentricity", "axis_ratio", "n_defects", "perim_ratio"]
MIN_AREA = 500
DEFECT_THRESHOLD = 0.04


def _defect_depths(contour: np.ndarray) -> np.ndarray:
    hull_idx = np.sort(cv2.convexHull(contour, returnPoints=False), axis=0)
    try:
        defects = cv2.convexityDefects(contour, hull_idx)
    except cv2.error:
        return np.zeros(0)
    if defects is None:
        return np.zeros(0)
    # OpenCV stores depth as a fixed-point number (x256). Its output shape
    # differs between versions, so flatten to (n, 4) first.
    return defects.reshape(-1, 4)[:, 3] / 256.0


def extract_features(mask: np.ndarray, contour: np.ndarray) -> dict[str, float]:
    A = float(cv2.contourArea(contour))
    hull = cv2.convexHull(contour)
    A_hull = float(cv2.contourArea(hull))
    x, y, w, h = cv2.boundingRect(contour)
    diag = float(np.hypot(w, h))

    depths = _defect_depths(contour)
    dmax = float(depths.max()) if depths.size else 0.0

    # Zero padding so that the distance transform treats the image border as
    # background (the arm usually touches the right edge).
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    R = float(cv2.distanceTransform(padded, cv2.DIST_L2, 5).max())
    A_mask = float(cv2.countNonZero(mask))

    m = cv2.moments(mask, binaryImage=True)
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    common = np.sqrt(4 * mu11**2 + (mu20 - mu02) ** 2)
    lam1 = (mu20 + mu02 + common) / 2
    lam2 = max((mu20 + mu02 - common) / 2, 1e-12)

    perimeter = float(cv2.arcLength(contour, True))

    return {
        "solidity": A / A_hull if A_hull > 0 else np.nan,
        "defect_depth": dmax / diag if diag > 0 else np.nan,
        "inscribed": np.pi * R**2 / A_mask if A_mask > 0 else np.nan,
        "extent": A / (w * h) if w * h > 0 else np.nan,
        "eccentricity": float(np.sqrt(1 - lam2 / lam1)),
        "axis_ratio": float(np.sqrt(lam1 / lam2)),
        "n_defects": float(np.sum(depths > DEFECT_THRESHOLD * diag)),
        "perim_ratio": perimeter**2 / (4 * np.pi * A) if A > 0 else np.nan,
    }


def features_from_image(img_bgr: np.ndarray) -> dict[str, float] | None:
    """Segment and featurise one image; None if segmentation fails."""
    mask, contour = segment_hand(img_bgr)
    if contour is None or cv2.contourArea(contour) < MIN_AREA:
        return None
    return extract_features(mask, contour)


def feature_matrix(images: np.ndarray, columns: list[str] = FEATURES) -> np.ndarray:
    """Feature matrix for a stack of images. Rows where segmentation fails are NaN."""
    X = np.full((len(images), len(columns)), np.nan)
    for i, img in enumerate(images):
        f = features_from_image(img)
        if f is not None:
            X[i] = [f[c] for c in columns]
    return X
