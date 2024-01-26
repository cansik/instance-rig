from typing import Tuple, Sequence, Optional

import cv2
import numpy as np


def extract_largest_contour(image: np.ndarray, black_bg: bool = False) -> np.ndarray:
    binary = extract_mask(image, black_bg)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    if len(contours) == 0:
        print("no contours in texture!")
        return image

    return max(contours, key=lambda c: cv2.contourArea(c))


def extract_largest_roi(image: np.ndarray, black_bg: bool = False,
                        background_color: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, int, int, int, int]:
    if background_color is not None:
        replacement_color = np.array((0, 0, 0) if black_bg else (255, 255, 255), dtype=np.uint8)
        image = np.where(np.all(image == background_color, axis=-1, keepdims=True), replacement_color, image)

    contour = extract_largest_contour(image, black_bg)
    x, y, w, h = cv2.boundingRect(contour)

    roi = image[y:y + h, x:x + w]
    return roi, y, y + h, x, x + w


def extract_mask(image: np.ndarray, is_black_bg: bool = False, margin: int = 0) -> np.ndarray:
    if len(image.shape) == 2 or image.shape[2] == 1:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if is_black_bg:
        ret, binary = cv2.threshold(gray, 0 + margin, 255, cv2.THRESH_BINARY)
    else:
        ret, binary = cv2.threshold(gray, 254 - margin, 255, cv2.THRESH_BINARY)
        binary = 255 - binary
    return binary


def extract_roi(image: np.ndarray, coordinates: Tuple[int, int, int, int], copy: bool = False) -> np.ndarray:
    xs, ys, w, h = coordinates
    roi = image[ys:ys + h, xs:xs + w]
    if copy:
        return np.array(roi, copy=True)
    return roi
