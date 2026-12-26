"""Extraction of the skyline from a photo."""

import cv2
import numpy as np
from PIL import Image, ImageOps
import config
from scipy.ndimage import median_filter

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

def skyline_from_mask(is_land: np.ndarray) -> np.ndarray:
    """Return the row of the skyline in each column (NaN where unknown), given which pixels are land (or edges)."""
    first_land_rows = is_land.argmax(axis=0)        # first land pixel from the top in each column
    skyline_rows = median_filter(first_land_rows, size=config.SKYLINE_MEDIAN_COLUMNS).astype(float)     # removes the spikes with median filter
    skyline_rows[~is_land.any(axis=0) | is_land[0]] = np.nan        # only sky, or no sky at the top: skyline unknown
    return skyline_rows

def sky_probability(photo: np.ndarray) -> np.ndarray:
    """Return the probability (0-1) that each pixel is sky, as a 320 x 320 matrix, using a neural network."""
    size_px = (config.SKY_NETWORK_INPUT_PX, config.SKY_NETWORK_INPUT_PX)
    reduced = cv2.resize(photo, size_px, interpolation=cv2.INTER_LINEAR)
    normalized = (reduced / 255 - config.SKY_NETWORK_MEAN) / config.SKY_NETWORK_STD     # from 0-255 to 0-1 (the network is trained on small values centered on 0)
    channels_first = normalized.transpose(2, 0, 1)      # (rows, columns, channels) -> (channels, rows, columns)
    batch = channels_first[np.newaxis]                  # the network expects a group of photos: here just one
    network_input = batch.astype(np.float32)            # the network uses 32-bit numbers
    network = cv2.dnn.readNetFromONNX(config.SKY_MODEL_FILE) # load the network from the file
    network.setInput(network_input)
    return network.forward()[0, 0]      # first photo, first channel. Returns a 320 x 320 matrix with the probability of sky (0-1) of each pixel

def canny_skyline(photo: np.ndarray) -> np.ndarray:
    """Return the skyline of a photo using Canny (course method)."""
    edges = detect_edges(preprocess(photo))
    return skyline_from_mask(edges > 0)

def network_skyline(photo: np.ndarray) -> np.ndarray:
    """Return the skyline of a photo using the neural network (default method)."""
    height_px, width_px = preprocess(photo).shape[:2]       # same size as in canny_skyline
    probability = cv2.resize(sky_probability(photo), (width_px, height_px), interpolation=cv2.INTER_LINEAR)     # 320 x 320 -> photo proportions
    return skyline_from_mask(probability <= config.SKY_THRESHOLD)       # land = not sky