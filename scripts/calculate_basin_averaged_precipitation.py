"""
Author: Andrew Vierbicher
Date: 2025-08-11
Purpose: The purpose of this script is to calculate the basin-averaged
precipitation for each of the catchments.
"""

from multiprocessing import Pool
from typing import Final, TypedDict
import os
import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame, Series, Timestamp
import pandas as pd
from xarray import Dataset, DataArray
import data.hourly_precipitation_data as hourly


# ==== Types ==== #
class InputData(TypedDict):
    site_mask: Dataset
    dates: Series


class OutputData(TypedDict):
    data: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/hourly_precipitation_data"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "basin_avg_precip.csv")
START_DATE: Final[Timestamp] = Timestamp(year=2005, month=1, day=1, hour=0)
END_DATE: Final[Timestamp] = Timestamp(year=2025, month=6, day=30, hour=23)
NUM_THREADS: Final[int] = 23
TMP_DIR: Final[str] = os.path.join(OUTPUT_DIR, "tmp")
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {
        "site_mask": hourly.load_watershed_masks(),
        "dates": Series(pd.date_range(start=START_DATE, end=END_DATE, freq="h")),
    }


def process_date(dt: Timestamp, masks: DataArray) -> DataFrame:
    """
    Construct the spatial average of each catchment for a single date
    """
    file_path: str = os.path.join(
        TMP_DIR, f"{dt.year}_{dt.month}_{dt.day}_{dt.hour}.csv"
    )
    if os.path.exists(file_path):
        return pd.read_csv(file_path, index_col=0)

    try:
        dataset: Dataset = hourly.get_hourly_precip_for_day(dt)
    except Exception:
        return DataFrame()
    # ppt_avg = dataset.tp.where(masks).mean(dim=["x", "y"])

    site_nos: list[str] = masks.catchment.values.tolist()
    ppt_np: NDArray = dataset.tp.values.squeeze()
    mask_np: NDArray = masks.values

    rows: list[dict] = []
    for site_no, mask in zip(site_nos, mask_np):
        mean_ppt = np.mean(ppt_np[mask])
        rows.append({"site_no": site_no, "ppt_kg_m2": mean_ppt, "datetime": dt})

    # df: DataFrame = pd.DataFrame(
    #     {"ppt_kg_m2": ppt_avg, "site_no": masks.catchment}
    # ).assign(datetime=dt)

    df = pd.DataFrame(rows)

    df.to_csv(file_path)

    return df


def func_wrapper(args: tuple[Timestamp, DataArray]) -> DataFrame:
    try:
        return process_date(*args)
    except Exception:
        return DataFrame()


def process_data(in_data: InputData) -> OutputData:
    os.makedirs(TMP_DIR, exist_ok=True)

    args: list[tuple[Timestamp, DataArray]] = [
        (dt, in_data["site_mask"].catchment_mask) for dt in in_data["dates"]
    ]

    num_total = len(args)

    all_dfs: list[DataFrame] = []
    with Pool(NUM_THREADS) as pool:
        for i, result in enumerate(pool.imap_unordered(func_wrapper, args)):
            all_dfs.append(result)
            print(f"There are {num_total - i} remaining", end="\r")

    return {"data": pd.concat(all_dfs).reset_index(drop=True)}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["data"].to_csv(OUTPUT_FILE)


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
