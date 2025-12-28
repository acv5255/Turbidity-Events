"""
Author: Andrew Vierbicher
Date: 2025-08-18
Purpose: The purpose of this script is to calculate
the mean turbidity value for each site used in this analysis
"""

import os
from typing import Final, TypedDict, Optional
from multiprocessing import Pool
import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from rich.traceback import install
import data.raw_turb_discharge_data as raw_data

install()


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


class SiteTurbidityStats(TypedDict):
    site_no: str
    mean_turbidity: float
    log_mean_turbidity: float
    median_turbidity: float
    min_turbidity: float
    max_turbidity: float
    std: float
    log_std: float
    cov: float
    log_cov: float
    qcd: float
    skewness: float
    kurtosis: float
    pctl_001: float
    pctl_1: float
    pctl_5: float
    pctl_10: float
    pctl_20: float
    pctl_25: float
    pctl_30: float
    pctl_40: float
    pctl_50: float
    pctl_60: float
    pctl_70: float
    pctl_75: float
    pctl_80: float
    pctl_90: float
    pctl_95: float
    pctl_99: float
    pctl_999: float
    iqr: float  # Interquartile range. 75th percentile - 25th percentile
    diff_1_99: float  # 99th percentile - 1st percentile
    diff_001_999: float  # 99.9th percentile - 0.1th percentile
    diff_1_99_norm: float  # 99th percentile - 1st percentile normalized by median
    diff_001_999_norm: (
        float  # 99.9th percentile - 0.1th percentile normalized by median
    )
    jan_turb: Optional[float]
    feb_turb: Optional[float]
    mar_turb: Optional[float]
    apr_turb: Optional[float]
    may_turb: Optional[float]
    jun_turb: Optional[float]
    jul_turb: Optional[float]
    aug_turb: Optional[float]
    sep_turb: Optional[float]
    oct_turb: Optional[float]
    nov_turb: Optional[float]
    dec_turb: Optional[float]


class OutputData(TypedDict):
    stats_df: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/catchment_attributes"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "turbidity_stats.csv")
PERCENTILES: list[float] = [
    0.001,
    0.01,
    0.05,
    0.1,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.75,
    0.8,
    0.9,
    0.95,
    0.99,
    0.999,
]
NUM_THREADS: Final[int] = 24
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    """Loads the list of site numbers with formatted raw data."""
    return {"site_nos": raw_data.formatted_site_nos()}


def data_cleaning_function(x: str | float) -> float:
    """Converts a value to a non-negative float, or NaN if invalid."""
    try:
        x_f: float = float(x)
        if x_f < 0:
            return float("nan")
        else:
            return x_f
    except (ValueError, TypeError):
        return float("nan")


def process_site(site_no: str) -> SiteTurbidityStats | dict[str, str]:
    """
    Calculates mean and median turbidity for a single site from its
    formatted raw data.
    """
    mean_turb = float("nan")
    log_mean_turb = float("nan")
    log_std = float("nan")
    median_turb = float("nan")
    try:
        df: DataFrame = raw_data.get_formatted_site(site_no)

        # Clean the turbidity data
        turb_series: Series = df["turbidity_fnu"].map(data_cleaning_function).dropna()

        # .mean() and .median() on an empty Series will correctly return NaN
        mean_turb = turb_series.mean()
        log_mean_turb = turb_series.map(np.log1p).mean()
        log_std = turb_series.map(np.log1p).std()
        median_turb = turb_series.median()
        pctls: dict[float, float] = turb_series.quantile(PERCENTILES).to_dict()

        iqr: float = pctls[0.75] - pctls[0.25]

        jan_turb = turb_series.loc[turb_series.index.month == 1].mean()  # type: ignore
        feb_turb = turb_series.loc[turb_series.index.month == 2].mean()  # type: ignore
        mar_turb = turb_series.loc[turb_series.index.month == 3].mean()  # type: ignore
        apr_turb = turb_series.loc[turb_series.index.month == 4].mean()  # type: ignore
        may_turb = turb_series.loc[turb_series.index.month == 5].mean()  # type: ignore
        jun_turb = turb_series.loc[turb_series.index.month == 6].mean()  # type: ignore
        jul_turb = turb_series.loc[turb_series.index.month == 7].mean()  # type: ignore
        aug_turb = turb_series.loc[turb_series.index.month == 8].mean()  # type: ignore
        sep_turb = turb_series.loc[turb_series.index.month == 9].mean()  # type: ignore
        oct_turb = turb_series.loc[turb_series.index.month == 10].mean()  # type: ignore
        nov_turb = turb_series.loc[turb_series.index.month == 11].mean()  # type: ignore
        dec_turb = turb_series.loc[turb_series.index.month == 12].mean()  # type: ignore

        res: SiteTurbidityStats = {
            "site_no": site_no,
            "mean_turbidity": mean_turb,
            "log_mean_turbidity": log_mean_turb,
            "median_turbidity": median_turb,
            "min_turbidity": turb_series.min(),
            "max_turbidity": turb_series.max(),
            "std": turb_series.std(),
            "log_std": log_std,
            "skewness": float(turb_series.skew()),  # type: ignore
            "kurtosis": float(turb_series.kurtosis()),  # type: ignore
            "iqr": iqr,
            "diff_1_99": pctls[0.99] - pctls[0.01],
            "diff_001_999": pctls[0.999] - pctls[0.001],
            "diff_1_99_norm": (pctls[0.99] - pctls[0.01]) / median_turb,
            "diff_001_999_norm": (pctls[0.999] - pctls[0.001]) / median_turb,
            "qcd": (pctls[0.75] - pctls[0.25]) / (pctls[0.75] + pctls[0.25]),
            "cov": mean_turb / turb_series.std(),
            "log_cov": log_mean_turb / log_std,
            "pctl_001": pctls[0.001],
            "pctl_1": pctls[0.01],
            "pctl_5": pctls[0.05],
            "pctl_10": pctls[0.1],
            "pctl_20": pctls[0.2],
            "pctl_25": pctls[0.25],
            "pctl_30": pctls[0.3],
            "pctl_40": pctls[0.4],
            "pctl_50": pctls[0.5],
            "pctl_60": pctls[0.6],
            "pctl_70": pctls[0.7],
            "pctl_75": pctls[0.75],
            "pctl_80": pctls[0.8],
            "pctl_90": pctls[0.9],
            "pctl_95": pctls[0.95],
            "pctl_99": pctls[0.99],
            "jan_turb": jan_turb,
            "feb_turb": feb_turb,
            "mar_turb": mar_turb,
            "apr_turb": apr_turb,
            "may_turb": may_turb,
            "jun_turb": jun_turb,
            "jul_turb": jul_turb,
            "aug_turb": aug_turb,
            "sep_turb": sep_turb,
            "oct_turb": oct_turb,
            "nov_turb": nov_turb,
            "dec_turb": dec_turb,
        }  # type: ignore
        return res

    except Exception as e:
        print(f"Failed to process site {site_no}: {e}")
        return {
            "site_no": site_no,
        }


def process_data(in_data: InputData) -> OutputData:
    """
    Processes all sites in parallel to calculate turbidity statistics.
    """
    site_nos = in_data["site_nos"]

    with Pool(NUM_THREADS) as pool:
        results = pool.map(process_site, site_nos)

    stats_df = pd.DataFrame(results)
    if not stats_df.empty:
        stats_df = stats_df.set_index("site_no")

    return {"stats_df": stats_df}


def save_data(out_data: OutputData) -> None:
    """Saves the calculated turbidity statistics to a CSV file."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["stats_df"].to_csv(OUTPUT_FILE)
    print(f"Saved mean turbidity data to {OUTPUT_FILE}")


# =================== #


def main() -> None:
    """Main workflow to load, process, and save data."""
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
