"""Mountain peaks from OpenStreetMap."""

import json
import os
import numpy as np
import requests
import config
from core.dem import Dem, elevation_at

def download_peaks() -> list[dict]:
    """Download the peaks of the area that have a name and an elevation."""
    south, west, north, east = config.PEAKS_AREA_DEG
    query = f'[out:json][timeout:{config.OVERPASS_TIMEOUT_S}]; node[natural=peak][name][ele~"^[0-9.]+$"]({south},{west},{north},{east}); out;'
    response = requests.post(config.OVERPASS_URL, data={"data": query}, headers={"User-Agent": config.HTTP_USER_AGENT}, timeout=config.OVERPASS_TIMEOUT_S)
    response.raise_for_status()                 # stops with an error if the server did not answer correctly

    peaks = []
    for node in response.json()["elements"]:    # a node is a point on the map
        tags = node["tags"]                     # its properties: name, elevation, ...
        peaks.append({
            "name": tags.get("name:it", tags["name"]),      # Italian name if there is one, otherwise the main name
            "latitude_deg": node["lat"],
            "longitude_deg": node["lon"],
            "elevation_m": float(tags["ele"]),              # the server sends it as text
        })
    return peaks

def load_peaks() -> list[dict]:
    """Return the peaks: they are downloaded only the first time, then read from the file."""
    if not os.path.exists(config.PEAKS_FILE):
        peaks = download_peaks()
        with open(config.PEAKS_FILE, "w", encoding="utf-8") as file:
            json.dump(peaks, file, ensure_ascii=False)
    with open(config.PEAKS_FILE, encoding="utf-8") as file:
        return json.load(file)

def restore_summits(dem: Dem, peaks: list[dict]) -> None:
    """Raise the summits of the DEM that are lower than their real elevation, by adding a cone on each of them (it modifies the DEM)."""
    cell_height_m = np.radians(dem.cell_size_deg) * config.EARTH_RADIUS_M       # north-south side of a cell (about 31 m)
    for peak in peaks:
        latitude_deg, longitude_deg, elevation_m = peak["latitude_deg"], peak["longitude_deg"], peak["elevation_m"]
        missing_m = elevation_m - elevation_at(dem, np.array([latitude_deg]), np.array([longitude_deg]))[0]
        if not 0 < missing_m <= config.SUMMIT_MAX_RAISE_M:      # already high enough, or probably a mistake in the map
            continue

        cell_width_m = cell_height_m * np.cos(np.radians(latitude_deg))         # east-west side: meridians get closer going north
        row = (dem.north_deg - latitude_deg) / dem.cell_size_deg - 0.5          # position of the peak in the matrix, as in elevation_at
        column = (longitude_deg - dem.west_deg) / dem.cell_size_deg - 0.5

        radius = int(missing_m / config.SUMMIT_SLOPE / cell_width_m) + 2        # cells reached by the cone (+2: margin)
        top, left = max(int(row) - radius, 0), max(int(column) - radius, 0)     # max: does not go outside the matrix
        area_m = dem.elevations_m[top:int(row) + radius + 1, left:int(column) + radius + 1]     # the part of the DEM around the peak

        rows, columns = np.indices(area_m.shape)                # row and column of each cell of the area
        distances_m = np.hypot((top + rows - row) * cell_height_m, (left + columns - column) * cell_width_m)    # distance of each cell from the peak
        cone_m = elevation_m - config.SUMMIT_SLOPE * distances_m
        np.maximum(area_m, cone_m, out=area_m)                  # keeps the higher one between terrain and cone, and writes it in the DEM