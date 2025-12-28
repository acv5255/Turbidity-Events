"""
Author: Andrew Vierbicher
Date: 2025-09-02
Purpose: The purpose of this script is to calculate various turbidity statistics
"""

from typing import TypedDict, Final
import os
from multiprocessing import Pool
import numpy as np
from pandas import DataFrame, Series
import data.hourly_turb_discharge as hourly_data


# ==== Types ==== #
class DischargeStats(TypedDict):
    site_no: str
    mean: float
    std: float
    log_mean: float
    log_std: float
    median: float
    min: float
    max: float
    pctl_5: float
    pctl_95: float
    pctl_10: float
    pctl_20: float
    pctl_30: float
    pctl_40: float
    pctl_50: float
    pctl_60: float
    pctl_70: float
    pctl_80: float
    pctl_90: float
    pctl_25: float
    pctl_75: float


class InputData(TypedDict):
    data: DataFrame


class OutputData(TypedDict):
    stats_df: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/catchment_attributes"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "discharge_stats.csv")
PERCENTILES: list[float] = [
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.25,
    0.75,
    0.05,
    0.95,
]
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"data": hourly_data.load_full_time_series()}


def process_site(site_no: str, df: DataFrame) -> DischargeStats:
    pctls: Series = df["discharge_mmd"].quantile(PERCENTILES)

    res: DischargeStats = {
        "site_no": site_no,
        "mean": df["discharge_mmd"].mean(),
        "std": (df["discharge_mmd"].std()),
        "log_mean": df["discharge_mmd"].map(lambda x: x + .1).map(np.log10).mean(),
        "log_std": df["discharge_mmd"].map(lambda x: x + .1).map(np.log10).std(),
        "median": df["discharge_mmd"].median(),
        "min": df["discharge_mmd"].min(),
        "max": df["discharge_mmd"].max(),
        "pctl_10": pctls[0.1],
        "pctl_20": pctls[0.2],
        "pctl_30": pctls[0.3],
        "pctl_40": pctls[0.4],
        "pctl_50": pctls[0.5],
        "pctl_60": pctls[0.6],
        "pctl_70": pctls[0.7],
        "pctl_80": pctls[0.8],
        "pctl_90": pctls[0.9],
        "pctl_25": pctls[0.25],
        "pctl_75": pctls[0.75],
        "pctl_5": pctls[0.05],
        "pctl_95": pctls[0.95],
    }

    return res


def process_data(in_data: InputData) -> OutputData:
    args: list[tuple[str, DataFrame]] = [
        (site_no, sub_df)  # type: ignore
        for site_no, sub_df in in_data["data"].groupby("site_no")  # type: ignore
    ]

    with Pool() as pool:
        results = pool.starmap(process_site, args)

    stats_df = DataFrame(results)
    stats_df = stats_df.set_index("site_no")
    stats_df.index = stats_df.index.map(lambda x: str(x).zfill(8))

    return {"stats_df": stats_df.sort_index()}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["stats_df"].to_csv(OUTPUT_FILE)
    print(f"Saved discharge statistics to {OUTPUT_FILE}")


# =================== #


def main() -> None:
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
