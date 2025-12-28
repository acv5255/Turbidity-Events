"""
Author: Andrew Vierbicher
Date: 2025-09-02
Purpose: The purpose of this script is to quantify the CQ values for each site
"""

from multiprocessing import Pool
from typing import TypedDict, Final
import os
import numpy as np
import scipy.stats as st
from pandas import DataFrame, Series
import data.catchment_attributes as attrs
import data.raw_turb_discharge_data as raw_data
import data.turb_discharge_components as comp


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


class OutputData(TypedDict):
    df: DataFrame


class CqResult(TypedDict):
    site_no: str
    slope: float
    intercept: float
    rvalue: float
    r_squared: float
    pvalue: float
    stderr: float


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/catchment_attributes"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "cq_parameters.csv")
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"site_nos": attrs.selected_sub_site_nos()}


def process_site(site_no: str) -> CqResult:
    df: DataFrame = comp.get_turb_site_components(site_no)
    x: Series = df["discharge"].map(np.log10)
    y: Series = df["turbidity_fnu"].map(lambda x: np.log10(x + 0.1))

    x.replace([np.inf, -np.inf], np.nan, inplace=True)
    y.replace([np.inf, -np.inf], np.nan, inplace=True)
    mask = x.notna() & y.notna()
    x = x[mask]
    y = y[mask]

    x = x.dropna()

    lin_res = st.linregress(x, y)

    return {
        "site_no": site_no,
        "slope": lin_res.slope,
        "intercept": lin_res.intercept,
        "rvalue": lin_res.rvalue,
        "r_squared": lin_res.rvalue**2,
        "pvalue": lin_res.pvalue,
        "stderr": lin_res.stderr,
    }


def process_data(in_data: InputData) -> OutputData:
    site_nos = in_data["site_nos"]

    with Pool() as pool:
        results = pool.map(process_site, site_nos)

    return {"df": DataFrame(results)}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["df"].to_csv(OUTPUT_FILE, index=False)
    print(f"Saved mean turbidity data to {OUTPUT_FILE}")


# =================== #
def main() -> None:
    """Main workflow to load, process, and save data."""
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
