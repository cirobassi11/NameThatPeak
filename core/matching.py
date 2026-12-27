"""Alignment of the photo skyline with the DEM skyline."""

import numpy as np
import config
from scipy.ndimage import uniform_filter1d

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

def resample_skyline(azimuths_deg: np.ndarray, elevations_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample the photo skyline with the same step as the DEM skyline."""
    known = ~np.isnan(elevations_deg)       # columns where the skyline was found
    azimuths_deg, elevations_deg = azimuths_deg[known], elevations_deg[known]

    step_deg = config.SKYLINE_AZIMUTH_STEP_DEG
    first_step = np.ceil(azimuths_deg[0] / step_deg)        # first multiple of the step inside the photo
    last_step = np.floor(azimuths_deg[-1] / step_deg)       # last multiple of the step inside the photo
    new_azimuths_deg = np.arange(first_step, last_step + 1) * step_deg

    columns_per_step = max(1, round(len(azimuths_deg) / len(new_azimuths_deg)))         # how many columns are there for each new sample
    smoothed_deg = uniform_filter1d(elevations_deg, size=columns_per_step)              # averages the columns of each step: avoids aliasing
    return new_azimuths_deg, np.interp(new_azimuths_deg, azimuths_deg, smoothed_deg)    # linear interpolation