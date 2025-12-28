"""
Author: Andrew Vierbicher
Date: 2025-08-11
Purpose: The purpose of this script is to construct the catchment polygons for each of the catchments to
get the basin-averaged precipitation
"""

from typing import Final, TypedDict
import os
import rioxarray  # noqa: F401
import numpy as np
from numpy.typing import NDArray
from shapely import MultiPolygon
import xarray as xr
from xarray import Dataset, DataArray
from geopandas import GeoDataFrame  # type: ignore
import data.hourly_precipitation_data as hourly_precip_data
import data.catchment_attributes as attrs
from shapely.geometry import Point


# ==== Types ==== #
class InputData(TypedDict):
    sites: GeoDataFrame
    grid: DataArray


class OutputData(TypedDict):
    sites: Dataset


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/hourly_precipitation_data"
MASK_FILE: Final[str] = os.path.join(OUTPUT_DIR, "watershed_masks.nc")
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    ppt: DataArray = hourly_precip_data.get_hourly_precip_for_day(2005, 1, 1, 0).tp

    lon_trans = ((ppt.longitude + 180) % 360) - 180
    ppt = ppt.assign_coords(longitude=lon_trans)

    return {"sites": attrs.catchment_polygons().sort_values(by="site_no"), "grid": ppt}


def process_site(poly: MultiPolygon, grid: DataArray) -> NDArray:
    mask = np.full(grid.shape, False)
    lon_min, lat_min, lon_max, lat_max = poly.bounds
    y_indices, x_indices = np.where(
        (grid.latitude >= lat_min)
        & (grid.latitude <= lat_max)
        & (grid.longitude >= lon_min)
        & (grid.longitude <= lon_max)
    )

    # Loop through only the candidate points and perform the precise check

    for y, x in zip(y_indices, x_indices):
        grid_point = Point(grid.longitude.values[y, x], grid.latitude.values[y, x])
        if poly.contains(grid_point):
            mask[y, x] = True  # If the point is inside, set the mask value to True

    if np.sum(mask) == 0:
        # Get the polygon's centroid
        centroid = poly.centroid

        # Calculate squared distance from the centroid to all grid points
        dist_sq = (grid.longitude - centroid.x) ** 2 + (grid.latitude - centroid.y) ** 2

        # Find the 1D index of the minimum distance
        min_idx_flat = dist_sq.argmin()

        # Convert the 1D index to 2D (y, x) coordinates
        nearest_y, nearest_x = np.unravel_index(min_idx_flat, dist_sq.shape)

        # Activate this single nearest point in the mask
        mask[nearest_y, nearest_x] = True

    return mask


def process_data(data: InputData) -> OutputData:
    all_masks: list[NDArray] = []

    poly: MultiPolygon
    for poly in data["sites"].geometry.tolist():  # type: ignore
        mask = process_site(poly, data["grid"])
        assert mask.sum() >= 0
        all_masks.append(mask)

    masks_3d_arr = np.stack(all_masks, axis=0)

    masks_ds = xr.Dataset(
        {
            "catchment_mask": (("catchment", "y", "x"), masks_3d_arr),
        },
        coords={
            "catchment": data["sites"]["site_no"].tolist(),
            "y": data["grid"].y,
            "x": data["grid"].x,
        },
    )

    return {"sites": masks_ds}


def save_data(data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data["sites"].to_netcdf(MASK_FILE)


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
