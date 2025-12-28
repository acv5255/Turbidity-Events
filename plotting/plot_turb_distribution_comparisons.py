"""
Author: Andrew Vierbicher
Date: 2025-08-31
Purpose: The purpose of this script is to plot the distances
between the actual turbidity distributions and the normal
ditributions described by the turbidity statistics
"""

from multiprocessing import Pool
from typing import TypedDict, Final
import os

from pandas import DataFrame
import data.raw_turb_discharge_data as raw_data
import data.catchment_attributes as attrs
import utils.plotting as pg


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/turb_statistics/site_distribution_comparisons"
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"site_nos": attrs.selected_sub_site_nos()}


def plot_func(site_no: str) -> None:
    """
    Plot the data for a given site number
    """
    df: DataFrame = raw_data.get_formatted_site(site_no)

    res = pg.turb_dist_comparison(df["turbidity_fnu"])

    res.ax.set_ylabel(f"Distribution comparison for {site_no}")
    res.fig.savefig(os.path.join(OUTPUT_DIR, f"{site_no}.png"), dpi=150)

    return


def plot_data(data: InputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pg.set_rc_params()
    with Pool() as pool:
        pool.map(plot_func, data["site_nos"])


# =================== #


def main() -> None:
    data = load_data()
    plot_data(data)


if __name__ == "__main__":
    main()
