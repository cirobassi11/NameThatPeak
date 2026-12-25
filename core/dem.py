"""Digital Elevation Model (DEM): loading and elevation lookup."""

from dataclasses import dataclass

import numpy as np
import rasterio
from scipy.ndimage import map_coordinates
import config

@dataclass
class Dem:
    """Grid of terrain elevations."""
    elevations_m: np.ndarray    # matrix of elevation values (meters)
    north_deg: float            # latitude of the northern edge of the matrix (degrees)
    west_deg: float             # longitude of the western edge of the matrix (degrees)
    cell_size_deg: float        # side of one cell of the matrix (degrees)

def load_dem(path: str) -> Dem:
    """Read a DEM tile from a GeoTIFF file."""
    with rasterio.open(path) as tile:
        return Dem(
            elevations_m=tile.read(1),  # a DEM has a single band (the elevation in metres)
            north_deg=tile.bounds.top,  # top edge of the matrix
            west_deg=tile.bounds.left,  # left edge of the matrix
            cell_size_deg=tile.res[0],  # cells are squares, so one of the two sizes is enough
        )

def elevation_at(dem: Dem, latitudes_deg: np.ndarray, longitudes_deg: np.ndarray) -> np.ndarray:
    """Return the elevations (meters) at the given points, NaN outside the DEM."""
    # distance (in degrees) from the edge, divided by the cell size. "-0.5" because each elevation refers to the center of its cell, not to its edge
    rows = (dem.north_deg - latitudes_deg) / dem.cell_size_deg - 0.5
    columns = (longitudes_deg - dem.west_deg) / dem.cell_size_deg - 0.5
    return map_coordinates( # reads the values ​​of a matrix at non-integer positions
        dem.elevations_m,
        [rows, columns],
        order=1,            # bilinear interpolation (weighted mean of the 4 nearest cells)
        cval=np.nan         # value if the position is outside the matrix
    )

def points_along_ray(latitude_deg: float, longitude_deg: float, azimuth_deg: float, distances_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return latitudes and longitudes (degrees) reached from a point along an azimuth."""
    latitude = np.radians(latitude_deg) # sine and cosine of numpy work in radians
    azimuth = np.radians(azimuth_deg)
    arcs = distances_m / config.EARTH_RADIUS_M  # distances as angles at the center of the Earth (radians = arc length / radius)

    # Destination points on a sphere
    latitudes = np.arcsin(
        np.sin(latitude) * np.cos(arcs)                         # contribution of the starting latitude
        + np.cos(latitude) * np.sin(arcs) * np.cos(azimuth)     # contribution of the northward movement
    )
    # Change in longitude: positive going east, negative going west
    longitude_offsets = np.arctan2(
        np.sin(azimuth) * np.sin(arcs) * np.cos(latitude),      # component due to the eastward movement
        np.cos(arcs) - np.sin(latitude) * np.sin(latitudes),    # component along the starting meridian
    )

    return np.degrees(latitudes), longitude_deg + np.degrees(longitude_offsets)     # back to degrees, offset added to the starting longitude

def elevation_angles(elevations_m: np.ndarray, distances_m: np.ndarray, observer_elevation_m: float) -> np.ndarray:
    """Return the angles (degrees above the horizontal) at which an observer sees the given points."""
    # how much distant points drop below the horizontal because the Earth is curved, reduced by refraction
    drops_m = distances_m**2 / (2 * config.EARTH_RADIUS_M) * (1 - config.REFRACTION_COEFFICIENT)
    heights_m = elevations_m - drops_m - observer_elevation_m   # apparent height above the observer
    return np.degrees(np.arctan2(heights_m, distances_m))       # angle of a right triangle from its two sides