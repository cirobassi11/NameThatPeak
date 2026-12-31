"""Alignment of the photo skyline with the DEM skyline."""

import numpy as np
import config
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate

def focal_length_px(focal_length_35mm: float, width_px: int, height_px: int) -> float:
    """Convert a 35 mm equivalent focal length to pixels."""
    diagonal_px = np.hypot(width_px, height_px)     # Pythagoras
    return focal_length_35mm * diagonal_px / config.FULL_FRAME_DIAGONAL_MM

def pixels_to_angles(columns_px: np.ndarray, rows_px: np.ndarray, width_px: int, height_px: int, focal_px: float, pitch_deg: float = 0, roll_deg: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return the azimuth (from the photo center) and the elevation of each pixel, in degrees, for a camera tilted by pitch_deg (positive: upwards) and turned sideways by roll_deg (positive: counter-clockwise)."""
    x = columns_px - (width_px - 1) / 2         # horizontal distance from the center (in pixel): positive to the right
    y = (height_px - 1) / 2 - rows_px           # vertical distance from the center (in pixel): positive upwards

    roll = np.radians(roll_deg)
    x, y = x * np.cos(roll) - y * np.sin(roll), x * np.sin(roll) + y * np.cos(roll)     # rotation around the center: straightens the photo

    pitch = np.radians(pitch_deg)
    up = y * np.cos(pitch) + focal_px * np.sin(pitch)           # rotation: how high the pixel really is
    forward = focal_px * np.cos(pitch) - y * np.sin(pitch)      # rotation: how far in front of us it really is

    azimuths_deg = np.degrees(np.arctan(x / forward))
    elevations_deg = np.degrees(np.arctan(up / np.hypot(x, forward)))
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

def alignment_errors(photo_deg: np.ndarray, dem_deg: np.ndarray) -> np.ndarray:
    """Slide the photo skyline along the 360° DEM skyline and return the error (degrees) at each position, ignoring the mean heights."""
    n = len(photo_deg)      # number of samples from the photo
    circle_deg = np.concatenate([dem_deg, dem_deg[:n - 1]])     # after 359.9° it starts again from 0°
    centered_deg = photo_deg - photo_deg.mean()                 # subtract the mean (don't know the camera's tilt)
    window = np.ones(n) / n                                     # correlating with this gives the mean of each window

    products = correlate(circle_deg, centered_deg / n, mode="valid")                        # cross-correlation
    window_means = correlate(circle_deg, window, mode="valid")                              # mean, in the window
    window_variances = correlate(circle_deg**2, window, mode="valid") - window_means**2     # variance = mean of the squares − square of the mean

    squared_errors = photo_deg.var() + window_variances - 2 * products      # (a - b)² = a² + b² - 2ab
    return np.sqrt(np.maximum(squared_errors, 0))                           # maximum: rounding could give negative values

def find_camera_azimuth(photo_azimuths_deg: np.ndarray, photo_deg: np.ndarray, dem_azimuths_deg: np.ndarray, dem_deg: np.ndarray) -> tuple[float, float]:
    """Return the azimuth of the photo center (degrees from north) and the alignment error (degrees)."""
    errors_deg = alignment_errors(photo_deg, dem_deg)
    best = errors_deg.argmin()      # position of the left edge of the photo
    return (dem_azimuths_deg[best] - photo_azimuths_deg[0]) % 360, errors_deg[best]     # returns the direction of the camera and the error

def align_photo(rows_px: np.ndarray, width_px: int, height_px: int, focal_px: float, dem_azimuths_deg: np.ndarray, dem_deg: np.ndarray, roll_deg: float = 0) -> tuple[float, float, float]:
    """Return the azimuth of the camera, its pitch and the alignment error, in degrees."""
    pitch_deg = 0       # first attempt: level camera
    for _ in range(config.PITCH_ITERATIONS):
        angles = pixels_to_angles(np.arange(width_px), rows_px, width_px, height_px, focal_px, pitch_deg, roll_deg)
        photo_azimuths_deg, photo_deg = resample_skyline(angles[0], angles[1])
        camera_azimuth_deg, error_deg = find_camera_azimuth(photo_azimuths_deg, photo_deg, dem_azimuths_deg, dem_deg)

        dem_part_deg = np.interp(camera_azimuth_deg + photo_azimuths_deg, dem_azimuths_deg, dem_deg, period=360)     # the part of the DEM skyline seen in the photo
        pitch_deg += dem_part_deg.mean() - photo_deg.mean()         # difference between the mean heights = missing tilt
    return camera_azimuth_deg, pitch_deg, error_deg

def find_camera(rows_px: np.ndarray, width_px: int, height_px: int, focal_px: float, dem_azimuths_deg: np.ndarray, dem_deg: np.ndarray) -> tuple[float, float, float, float, float]:
    """Try many focal lengths and rolls and return the best azimuth, pitch, roll (degrees), focal length (pixels) and error (degrees)."""
    first_azimuth_deg = align_photo(rows_px, width_px, height_px, focal_px, dem_azimuths_deg, dem_deg)[0]       # direction found with the declared focal length
    best_error_deg = np.inf     # any real error is smaller than this
    for scale in np.linspace(1 - config.FOCAL_SEARCH_RANGE, 1 + config.FOCAL_SEARCH_RANGE, config.FOCAL_SEARCH_COUNT):      # 0.80, 0.81, ... 1.20
        for roll_deg in np.linspace(-config.ROLL_SEARCH_MAX_DEG, config.ROLL_SEARCH_MAX_DEG, config.ROLL_SEARCH_COUNT):     # -2, -1.5, ... 2
            azimuth_deg, pitch_deg, error_deg = align_photo(rows_px, width_px, height_px, focal_px * scale, dem_azimuths_deg, dem_deg, roll_deg)
            difference_deg = abs((azimuth_deg - first_azimuth_deg + 180) % 360 - 180)                   # angle between the two directions (359° and 1° differ by 2°)
            if difference_deg <= config.AZIMUTH_SEARCH_RANGE_DEG and error_deg < best_error_deg:        # keep the best combination found so far
                best_error_deg = error_deg
                best_camera = (azimuth_deg, pitch_deg, roll_deg, focal_px * scale)
    return *best_camera, best_error_deg

def angles_to_pixels(azimuths_deg: np.ndarray, elevations_deg: np.ndarray, width_px: int, height_px: int, focal_px: float, pitch_deg: float, roll_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the column and the row where each direction appears in the photo (NaN if it is behind the camera): the inverse of pixels_to_angles."""
    azimuths, elevations = np.radians(azimuths_deg), np.radians(elevations_deg)     # azimuths are measured from the photo center
    pitch, roll = np.radians(pitch_deg), np.radians(roll_deg)

    x = np.cos(elevations) * np.sin(azimuths)           # each direction as an arrow of length 1: how much it goes to the right
    up = np.sin(elevations)                             # how much it goes up
    forward = np.cos(elevations) * np.cos(azimuths)     # how much it goes forward

    y = up * np.cos(pitch) - forward * np.sin(pitch)            # opposite rotation of the pitch
    depth = up * np.sin(pitch) + forward * np.cos(pitch)        # how far it is along the direction of the camera
    depth = np.where(depth > 0, depth, np.nan)                  # what is behind the camera is not in the photo

    x, y = x / depth * focal_px, y / depth * focal_px           # projection on the photo (pixel from the center)
    x, y = x * np.cos(roll) + y * np.sin(roll), y * np.cos(roll) - x * np.sin(roll)     # opposite rotation of the roll
    return x + (width_px - 1) / 2, (height_px - 1) / 2 - y      # column and row