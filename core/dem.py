"""Digital Elevation Model (DEM): loading and elevation lookup."""

from dataclasses import dataclass

import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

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
            north_deg=tile.bounds.top,  # Top edge of the matrix
            west_deg=tile.bounds.left,  # Left edge of the matrix
            cell_size_deg=tile.res[0],  # Cells are squares, so one of the two sizes is enough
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