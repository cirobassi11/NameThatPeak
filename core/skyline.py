"""Extraction of the skyline from a photo."""

import cv2
import numpy as np
from PIL import Image, ImageOps
import config

def load_photo(photo_file) -> np.ndarray:
    """Read a photo as a matrix of RGB pixels (height x width x 3)."""
    image = ImageOps.exif_transpose(Image.open(photo_file))     # phones save rotated photos: turn them upright
    return np.array(image.convert("RGB"))

def preprocess(photo: np.ndarray) -> np.ndarray:
    """Reduce the size and the noise of a photo."""
    height_px, width_px = photo.shape[:2]
    new_width_px = config.PHOTO_WORKING_WIDTH_PX
    new_height_px = round(height_px * new_width_px / width_px)      # keeps the proportions
    reduced = cv2.resize(photo, (new_width_px, new_height_px), interpolation=cv2.INTER_AREA)    # averages the pixels: avoids aliasing
    kernel_size = (config.PHOTO_GAUSSIAN_KERNEL_PX, config.PHOTO_GAUSSIAN_KERNEL_PX)
    return cv2.GaussianBlur(reduced, kernel_size, 0)    # first step of Canny: removes noise (0 = strength chosen from the kernel size)

def detect_edges(photo: np.ndarray) -> np.ndarray:
    """Return the edges of a preprocessed photo (255 = edge, 0 = no edge), using Canny."""
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(
        gray,
        config.CANNY_LOW_THRESHOLD,
        config.CANNY_HIGH_THRESHOLD,
        L2gradient=True     # exact gradient strength: sqrt(gx² + gy²) instead of |gx| + |gy|
    )