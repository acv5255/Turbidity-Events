"""
Author: Andrew Vierbicher
Date: 2025-08-07
Purpose: The purpose of this script is to aggregate the cleaned turbidity and discharge data into hourly results
"""

from multiprocessing import Pool
import os
from typing import Final, Optional, TypedDict
import pandas as pd
from pandas import DataFrame
import data.raw_turb_discharge_data as raw_data
from utils.resampling import resample_hourly


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


class DescriptionRow(TypedDict):
    site_no: str
    num_turbidity: int
    num_discharge: int
    num_overlapping: int


class OutputData(TypedDict):
    data_desc: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/hourly_turb_discharge"
SITE_DATA: Final[str] = os.path.join(OUTPUT_DIR, "site_data")
DATA_DESCRIPTION_FILE_NAME: Final[str] = "data_description.csv"
# START_DATE: Final[str] = "2005-01-01 00:00:00"
# END_DATE: Final[str] = "2025-08-06 23:00:00"
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"site_nos": raw_data.formatted_site_nos()}


def data_cleaning_function(x: str | float) -> float:
    try:
        x_f: float = float(x)
        if x_f < 0:
            return float("nan")
        else:
            return x_f
    except Exception:
        return float("nan")


def process_site(site_no: str) -> Optional[DescriptionRow]:
    """
    This function loads the turbidity and discharge data at a sub-hourly time scale and
    aggregates it to the hourly scale
    """
    df: DataFrame = raw_data.get_formatted_site(site_no)
    df["turbidity_fnu"] = df["turbidity_fnu"].astype(float).map(data_cleaning_function)
    df["discharge_cms"] = df["discharge_cms"].astype(float).map(data_cleaning_function)

    hourly_df = resample_hourly(df)

    num_overlapping = hourly_df.dropna().shape[0]

    if num_overlapping == 0:
        return None

    hourly_df.to_csv(os.path.join(SITE_DATA, f"{site_no}.csv"))

    return {
        "site_no": site_no,
        "num_turbidity": df["turbidity_fnu"].count(),
        "num_discharge": df["discharge_cms"].count(),
        "num_overlapping": num_overlapping,
    }


def process_data(in_data: InputData) -> OutputData:
    os.makedirs(SITE_DATA, exist_ok=True)

    with Pool() as pool:
        rows: list[Optional[DescriptionRow]] = pool.map(
            process_site, in_data["site_nos"]
        )

    good_rows: list[DescriptionRow] = [row for row in rows if row is not None]

    return {
        "data_desc": pd.DataFrame(good_rows).set_index("site_no"),
    }


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["data_desc"].to_csv(os.path.join(OUTPUT_DIR, DATA_DESCRIPTION_FILE_NAME))


# =================== #


def main() -> None:
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
