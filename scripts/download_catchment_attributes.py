"""
Author: Andrew Vierbicher
Date: 2025-08-08
Purpose: The purpose of this script is to download the watershed polygons for each of the gages included
in the turbidity watershed and also download other static attributes for each of the watersheds
"""

from typing import Final, TypedDict
import os
from pynhd import NLDI
from pynhd import nhdplus_attrs_s3
from geopandas import GeoDataFrame  # type: ignore
from pandas import DataFrame
import data
from data.hourly_turb_discharge import hourly_site_nos


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


class OutputData(TypedDict):
    basin_attributes: DataFrame
    basin_polygons: GeoDataFrame
    site_comid_gdf: GeoDataFrame
    attr_desc_df: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/catchment_attributes"
ATTRIBUTE_FILE_NAME: Final[str] = "catchment_attributes.csv"
POLYGON_FILE_NAME: Final[str] = "catchment_polygons.gpkg"
COMID_FILE_NAME: Final[str] = "site_comid_locations.gpkg"
ATTRIBUTE_DESC_FILE_NAME: Final[str] = "attribute_descriptions.csv"
COMID_TEST_DISTANCES: Final[list[int]] = [
    25,
    100,
    250,
    500,
    1000,
]  # meters; distance to nearest COMID to find. Start smallest and just get larger
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"site_nos": hourly_site_nos()}


def process_data(in_data: InputData) -> OutputData:
    # Initialize accessing data
    nldi: NLDI = NLDI()

    # Download basin polygons
    print(f"Downloading basin polygons {len(in_data['site_nos'])}")
    basin_gdf: GeoDataFrame = nldi.get_basins(in_data["site_nos"])
    basin_gdf["site_no"] = basin_gdf.index.map(lambda x: x.split("-")[-1])
    basin_site_nos: list[str] = basin_gdf["site_no"].tolist()

    print(f"Found {len(basin_site_nos)} basins")

    # Get the nearest comid for each basin for getting attributes
    formatted_site_nos: list[str] = [f"USGS-{site_no}" for site_no in basin_site_nos]
    site_gdf: GeoDataFrame = nldi.getfeature_byid(
        fsource="nwissite", fids=formatted_site_nos
    ).dropna(subset=["comid"])

    # Download basin attribute names
    full_attr_df: DataFrame = nhdplus_attrs_s3()
    tot_attrs: DataFrame = full_attr_df.loc[
        full_attr_df.ID.map(lambda x: x.startswith("TOT_"))
    ]

    # Download basin attributes
    print(f"Downloading basin attributes: {len(site_gdf)}")
    basin_attrs: DataFrame = nldi.get_characteristics(
        tot_attrs.ID.tolist(), comids=site_gdf.comid.tolist()
    )

    return {
        "basin_attributes": basin_attrs,
        "basin_polygons": basin_gdf,
        "site_comid_gdf": site_gdf,
        "attr_desc_df": tot_attrs,
    }


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["basin_attributes"].to_csv(os.path.join(OUTPUT_DIR, ATTRIBUTE_FILE_NAME))
    out_data["basin_polygons"].to_file(
        os.path.join(OUTPUT_DIR, POLYGON_FILE_NAME), driver="GPKG"
    )
    out_data["site_comid_gdf"].to_file(os.path.join(OUTPUT_DIR, COMID_FILE_NAME))
    out_data["attr_desc_df"].to_csv(os.path.join(OUTPUT_DIR, ATTRIBUTE_DESC_FILE_NAME))


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
