"""Digital Elevation Model (DEM): loading and elevation lookup."""

from dataclasses import dataclass

import numpy as np
import rasterio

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

def elevation_at(dem: Dem, latitude_deg: float, longitude_deg: float) -> float:
    """Return the elevation (meters) of the cell containing the given point."""
    row = int((dem.north_deg - latitude_deg) / dem.cell_size_deg)       # Row number = degrees south of the northern edge, divided by the cell size.
    column = int((longitude_deg - dem.west_deg) / dem.cell_size_deg)    # Column number = degrees east of the western edge, divided by the cell size
    return float(dem.elevations_m[row, column])