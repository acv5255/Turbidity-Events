"""
Author: Andrew Vierbicher
Date: 2025-08-06
Purpose: The purpose of this script is to convert the raw USGS turbidity
data that I obtained from the server to a standard form with
two standard columns: `turbidity_fnu` and `discharge_cms`. These files
will be written to another directory by site.
"""

from multiprocessing import Pool
from typing import Final, TypedDict
import os

from pandas import DataFrame
import data.raw_turb_discharge_data as raw_data
from utils.usgs_data import merge_site_turb_discharge


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


class OutputData(TypedDict):
    pass


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/raw_turb_discharge_data/formatted_sites"
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"site_nos": raw_data.raw_site_nos()}


def process_site(site_no: str) -> None:
    raw_df: DataFrame = raw_data.get_raw_site(site_no)
    new_df = merge_site_turb_discharge(raw_df)
    new_df.to_csv(os.path.join(OUTPUT_DIR, f"{site_no}.csv"))


def process_data(in_data: InputData) -> OutputData:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with Pool(24) as pool:
        pool.map(process_site, in_data["site_nos"])

    return {}


def save_data(out_data: OutputData) -> None:
    return None


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
