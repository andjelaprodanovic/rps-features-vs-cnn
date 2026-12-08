"""Hand segmentation from the green (chroma-key) background."""

from __future__ import annotations

import cv2
import numpy as np

# Hue-based green key. Hue is far less sensitive to illumination than the
# value channel, so the threshold stays valid under brightness changes.
GREEN_LOWER = np.array([30, 40, 40])
GREEN_UPPER = np.array([95, 255, 255])
_KERNEL = np.ones((7, 7), np.uint8)


def segment_hand(img_bgr: np.ndarray):
    """Segment the hand from the green background.

    Steps: HSV chroma key -> morphological opening and closing -> keep the
    largest 8-connected component (this also drops the small watermark in a
    corner of some images) -> fill holes by redrawing the outer contour.

    Returns (mask, contour): a filled uint8 mask (0/255) and the outer contour,
    or (None, None) if nothing was found.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    fg = cv2.bitwise_not(cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _KERNEL, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _KERNEL, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return None, None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    clean = np.uint8(labels == largest) * 255

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    return filled, contour
