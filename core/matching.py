"""Alignment of the photo skyline with the DEM skyline."""

import numpy as np
import config

def focal_length_px(focal_length_35mm: float, width_px: int, height_px: int) -> float:
    """Convert a 35 mm equivalent focal length to pixels."""
    diagonal_px = np.hypot(width_px, height_px)     # Pythagoras
    return focal_length_35mm * diagonal_px / config.FULL_FRAME_DIAGONAL_MM

def pixels_to_angles(columns_px: np.ndarray, rows_px: np.ndarray, width_px: int, height_px: int, focal_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the azimuth and the elevation of each pixel, in degrees, for a level camera."""
    x = columns_px - (width_px - 1) / 2         # horizontal distance from the center (pixel): positive to the right
    y = (height_px - 1) / 2 - rows_px           # vertical distance from the center (pixel): positive upwards
    azimuths_deg = np.degrees(np.arctan(x / focal_px))
    elevations_deg = np.degrees(np.arctan(y / np.hypot(x, focal_px)))
    return azimuths_deg, elevations_deg