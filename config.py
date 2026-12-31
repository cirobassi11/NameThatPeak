"""Constants and default parameters."""

EARTH_RADIUS_M = 6_371_000                                          # mean radius of the Earth (meters)
REFRACTION_COEFFICIENT = 0.13                                       # fraction of the Earth's curvature compensated by atmospheric refraction

OBSERVER_HEIGHT_M = 1.7                                             # height of the camera above the ground (meters)

SKYLINE_AZIMUTH_STEP_DEG = 0.1                                      # sampling step of the skyline (degrees)
SKYLINE_MIN_DISTANCE_M = 100                                        # first point along each ray: skips the ground around the observer (meters)
SKYLINE_MAX_DISTANCE_M = 100_000                                    # last point along each ray (meters)
SKYLINE_DISTANCE_STEP_M = 30                                        # step between points, about one DEM cell (meters)

DEM_FOLDER = "data/dem"                                             # folder with the DEM tiles (GeoTIFF files)

PHOTO_WORKING_WIDTH_PX = 1024                                       # photos are reduced to this width before processing (pixels)
PHOTO_GAUSSIAN_KERNEL_PX = 5                                        # side of the Gaussian filter window, must be odd (pixels)

CANNY_LOW_THRESHOLD = 30                                            # below this gradient a pixel is discarded
CANNY_HIGH_THRESHOLD = 90                                           # above this gradient a pixel is a strong edge; in between it is weak

SKYLINE_MEDIAN_COLUMNS = 5                                          # window of the median filter that removes the spikes, must be odd (columns)

SKY_MODEL_FILE = "data/models/skyseg.onnx"                          # pretrained sky segmentation network
SKY_NETWORK_INPUT_PX = 320                                          # the network only accepts 320 x 320 images (pixels)
SKY_NETWORK_MEAN = (0.485, 0.456, 0.406)                            # mean of R, G, B in the training photos
SKY_NETWORK_STD = (0.229, 0.224, 0.225)                             # standard deviation of R, G, B in the training photos

SKY_THRESHOLD = 0.5                                                 # a pixel is sky if its probability is above this value

FULL_FRAME_DIAGONAL_MM = 43.27                                      # diagonal of a 36 x 24 mm sensor: reference for 35 mm equivalent focal lengths

PITCH_ITERATIONS = 3                                                # times the camera tilt is estimated: each time it gets more precise

FOCAL_SEARCH_RANGE = 0.2                                            # tried focal lengths: from 20% shorter to 20% longer than the declared one
FOCAL_SEARCH_COUNT = 41                                             # number of focal lengths tried: one every 1%
ROLL_SEARCH_MAX_DEG = 2                                             # tried rolls: from -2 to +2 degrees
ROLL_SEARCH_COUNT = 9                                               # number of rolls tried: one every 0.5 degrees

PEAKS_FILE = "data/peaks.json"                                      # downloaded peaks: delete this file to download them again
PEAKS_AREA_DEG = (45, 9, 48, 14)                                    # south, west, north, east: same area as the DEM (degrees)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"            # server that answers queries on OpenStreetMap data
OVERPASS_TIMEOUT_S = 180                                            # longest time we wait for the answer (seconds)
HTTP_USER_AGENT = "mountain-labels/0.1 (university project)"        # tells the server which program is asking

SUMMIT_SLOPE = 2                                                    # slope of the cone added on each summit: 2 m down for every meter away from it (63°)
SUMMIT_MAX_RAISE_M = 400                                            # larger differences are considered mistakes in the map (meters)

AZIMUTH_SEARCH_RANGE_DEG = 5                                        # focal length and roll can move the first azimuth found by at most this much (degrees)
PEAK_TOLERANCE_DEG = 0.1                                            # a peak is still visible if the terrain in front covers it by less than this (degrees)