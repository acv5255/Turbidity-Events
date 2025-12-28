"""
Author: Andrew Vierbicher
Date: 2025-08-12
Purpose: The purpose of this script is to merge the turbidity, discharge, and precipitation data
Additionally, this script converts the units of streamflow from cubic meters per second to millimeters per day
"""

import os
from typing import Final, TypedDict
import pandas as pd
from pandas import DataFrame
from rich.traceback import install
from data.hourly_precipitation_data import load_basin_avg_precip
import data.hourly_turb_discharge as hourly
import data.catchment_attributes as attrs

install(show_locals=True)


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]
    ppt: DataFrame
    area_dict: dict[str, float]


class OutputData(TypedDict):
    comb_data: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/hourly_turb_discharge"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "combined_data.csv")
CATCHMENT_ATTRIBUTE_NAME: Final[str] = NotImplemented
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    ppt = load_basin_avg_precip()
    ppt.index -= pd.Timedelta(
        hours=1
    )  # Set the precipitation to the start of the time period
    ppt.set_index(["site_no", ppt.index], inplace=True)  # type: ignore

    attr_df: DataFrame = attrs.relevant_attributes()
    area_dict: dict[str, float] = attr_df["TOT_BASIN_AREA"].to_dict()

    return {
        "site_nos": hourly.hourly_site_nos(),
        "ppt": ppt,
        "area_dict": area_dict,
    }


def process_data(data: InputData) -> OutputData:
    ppt: DataFrame = data["ppt"]
    num_sites: int = len(data["site_nos"])
    areas: dict[str, float] = data["area_dict"]

    dfs: list[DataFrame] = []
    failed_sites: list[str] = []
    for i, site_no in enumerate(data["site_nos"]):
        try:
            df: DataFrame = hourly.get_hourly_site(site_no)
            ppt_df = ppt.xs(site_no, level="site_no").copy()
            ppt_df.index = ppt_df.index.tz_localize("UTC")  # type: ignore
            df["ppt_kg_m2"] = ppt_df["ppt_kg_m2"]
            df["site_no"] = site_no
            df["discharge_mmd"] = df["discharge_cms"] * 86.4 / areas[site_no]
            dfs.append(df.drop(columns=["discharge_cms"]))
            print(f"{num_sites - i - 1} sites remaining\r", end="")
        except Exception:
            failed_sites.append(site_no)

            pass

    comb_df = pd.concat(dfs)

    print(f"Failed on {len(failed_sites)} sites: {failed_sites}")

    return {"comb_data": comb_df}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["comb_data"].to_csv(OUTPUT_FILE)


# =================== #


def main() -> None:
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
