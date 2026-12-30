"""Digital Elevation Model (DEM): loading and elevation lookup."""

from dataclasses import dataclass

import numpy as np
from pathlib import Path
from rasterio.merge import merge
from scipy.ndimage import map_coordinates
import config

@dataclass
class Dem:
    """Grid of terrain elevations."""
    elevations_m: np.ndarray    # matrix of elevation values (meters)
    north_deg: float            # latitude of the northern edge of the matrix (degrees)
    west_deg: float             # longitude of the western edge of the matrix (degrees)
    cell_size_deg: float        # side of one cell of the matrix (degrees)

def load_dem() -> Dem:
    """Read all the DEM tiles (GeoTIFF files) and join them into a single matrix."""
    tile_paths = sorted(Path(config.DEM_FOLDER).glob("*.tif"))      # all the .tif files in the folder
    elevations_m, transform = merge(tile_paths, nodata=np.nan)      # cells not covered by any tile become nan
    return Dem(
        elevations_m=elevations_m[0],   # a DEM has a single band (the elevation in meters)
        north_deg=transform.f,          # top edge of the matrix
        west_deg=transform.c,           # left edge of the matrix
        cell_size_deg=transform.a,      # cells are squares, so one of the two sizes is enough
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

def render_skyline(dem: Dem, latitude_deg: float, longitude_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the 360° skyline seen from a point: azimuths and elevation angles (degrees)."""
    observer_elevation_m = observer_elevation(dem, latitude_deg, longitude_deg) # altitude of the observer

    azimuths_deg = np.arange(0, 360, config.SKYLINE_AZIMUTH_STEP_DEG)                                                       # all the directions (0, 0.1, 0.2, ... 359.9)
    distances_m = np.arange(config.SKYLINE_MIN_DISTANCE_M, config.SKYLINE_MAX_DISTANCE_M, config.SKYLINE_DISTANCE_STEP_M)   # all the distances (100, 130, 160, ...)

    skyline_deg = np.zeros(len(azimuths_deg)) # skyline initialization
    for index, azimuth_deg in enumerate(azimuths_deg):                                                              # iteration on directions
        latitudes_deg, longitudes_deg = points_along_ray(latitude_deg, longitude_deg, azimuth_deg, distances_m)     # coordinates of the points
        elevations_m = elevation_at(dem, latitudes_deg, longitudes_deg)                                             # altitude of the points
        angles_deg = elevation_angles(elevations_m, distances_m, observer_elevation_m)                              # angular altitude of the points 
        skyline_deg[index] = np.nanmax(angles_deg)                                                                  # the point that looks highest hides all the others (nan = outside the DEM)
    return azimuths_deg, skyline_deg

def azimuths_and_distances(latitude_deg: float, longitude_deg: float, latitudes_deg: np.ndarray, longitudes_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the azimuths (degrees) and the distances (meters) of the given points, seen from a position: the inverse of points_along_ray."""
    latitude, latitudes = np.radians(latitude_deg), np.radians(latitudes_deg)
    longitude_offsets = np.radians(longitudes_deg - longitude_deg)

    # position of each point on a sphere of radius 1, as seen from the observer
    east = np.cos(latitudes) * np.sin(longitude_offsets)
    north = np.cos(latitude) * np.sin(latitudes) - np.sin(latitude) * np.cos(latitudes) * np.cos(longitude_offsets)
    up = np.sin(latitude) * np.sin(latitudes) + np.cos(latitude) * np.cos(latitudes) * np.cos(longitude_offsets)

    azimuths_deg = np.degrees(np.arctan2(east, north)) % 360    # direction: 0 = north, 90 = east
    arcs = np.arctan2(np.hypot(east, north), up)                # distances as angles at the center of the Earth (radians)
    return azimuths_deg, arcs * config.EARTH_RADIUS_M

def observer_elevation(dem: Dem, latitude_deg: float, longitude_deg: float) -> float:
    """Return the elevation of the camera (meters): the terrain plus the height of a person."""
    return elevation_at(dem, np.array([latitude_deg]), np.array([longitude_deg]))[0] + config.OBSERVER_HEIGHT_M