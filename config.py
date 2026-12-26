"""Constants and default parameters."""

EARTH_RADIUS_M = 6_371_000      # mean radius of the Earth (meters)
REFRACTION_COEFFICIENT = 0.13   # fraction of the Earth's curvature compensated by atmospheric refraction

OBSERVER_HEIGHT_M = 1.7             # height of the camera above the ground (meters)

SKYLINE_AZIMUTH_STEP_DEG = 0.1      # sampling step of the skyline (degrees)
SKYLINE_MIN_DISTANCE_M = 100        # first point along each ray: skips the ground around the observer (meters)
SKYLINE_MAX_DISTANCE_M = 100_000    # last point along each ray (meters)
SKYLINE_DISTANCE_STEP_M = 30        # step between points, about one DEM cell (meters)

DEM_FOLDER = "data/dem"     # folder with the DEM tiles (GeoTIFF files)

PHOTO_WORKING_WIDTH_PX = 1024       # photos are reduced to this width before processing (pixels)
PHOTO_GAUSSIAN_KERNEL_PX = 5        # side of the Gaussian filter window, must be odd (pixels)

CANNY_LOW_THRESHOLD = 30            # below this gradient a pixel is discarded
CANNY_HIGH_THRESHOLD = 90           # above this gradient a pixel is a strong edge; in between it is weak

SKYLINE_MEDIAN_COLUMNS = 5          # window of the median filter that removes the spikes, must be odd (columns)