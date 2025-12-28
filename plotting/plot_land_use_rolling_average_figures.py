"""
Author: Andrew Vierbicher
Date: 2025-08-21
Purpose: The purpose of this script is to plot how individual metrics vary according to land use metrics, like
urban area and other NLCD metrics
"""

import os
from typing import Final, TypedDict
from pandas import Series
import matplotlib.pyplot as plt
from pandas import DataFrame
import data.catchment_attributes as attrs
from utils.plotting.config import set_rc_params


# ==== Types ==== #
class InputData(TypedDict):
    comb_df: DataFrame
    stat_columns: list[str]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/turb_statistics/moving_averages"
ORDERED_COLS: Final[list[str]] = [
    "percent_agricultural",
    "percent_urban",
    "percent_undeveloped",
    "TOT_TWI",
    "TOT_TAV7100_ANN",
    "TOT_TILES92",
    "TOT_WBM_DT_AET_2012",
    "TOT_WBM_DT_PET_2012",
    "TOT_WBM_DT_PPT_2012",
    "TOT_SILTAVE",
    "TOT_CLAYAVE",
    "TOT_SANDAVE",
    "TOT_PERMAVE",
    "TOT_POPDENS10",
    "TOT_BASIN_SLOPE",
    "TOT_BASIN_AREA",
    "TOT_STREAM_SLOPE",
    "TOT_STRM_DENS",
    "TOT_TOTAL_ROAD_DENS",
    "TOT_NORM_STORAGE2013",
    "aridity_index",
    "evaporative_index",
]
STAT_COLS: Final[list[str]] = ["mean_turbidity", "median_turbidity", "std", "iqr"]
WINDOW_SIZE: Final[int] = 25
SCALES: dict[str, str] = {
    "percent_agricultural": "linear",
    "percent_urban": "linear",
    "percent_undeveloped": "linear",
    "TOT_TWI": "linear",
    "TOT_TAV7100_ANN": "linear",
    "TOT_TILES92": "linear",
    "TOT_WBM_DT_AET_2012": "linear",
    "TOT_WBM_DT_PET_2012": "linear",
    "TOT_WBM_DT_PPT_2012": "linear",
    "TOT_SILTAVE": "linear",
    "TOT_CLAYAVE": "linear",
    "TOT_SANDAVE": "linear",
    "TOT_PERMAVE": "log",
    "TOT_POPDENS10": "linear",
    "TOT_BASIN_SLOPE": "linear",
    "TOT_BASIN_AREA": "log",
    "TOT_STREAM_SLOPE": "linear",
    "TOT_STRM_DENS": "symlog",
    "TOT_TOTAL_ROAD_DENS": "symlog",
    "TOT_NORM_STORAGE2013": "symlog",
    "aridity_index": "linear",
    "evaporative_index": "linear",
}
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    attr_df: DataFrame = attrs.relevant_attributes()

    lu_df: DataFrame = attrs.land_use_components()
    turb_df: DataFrame = attrs.turbidity_stats()
    comb_df = attr_df.merge(
        lu_df, left_index=True, right_index=True, how="inner"
    ).merge(turb_df, left_index=True, right_index=True, how="inner")

    comb_df["evaporative_index"] = (
        comb_df["TOT_WBM_DT_AET_2012"] / comb_df["TOT_WBM_DT_PPT_2012"]
    )
    comb_df["aridity_index"] = (
        comb_df["TOT_WBM_DT_PET_2012"] / comb_df["TOT_WBM_DT_PPT_2012"]
    )

    return {"comb_df": comb_df, "stat_columns": STAT_COLS}


def plot_stat(df: DataFrame, var: str) -> None:
    set_rc_params()
    for col in ORDERED_COLS:
        fig, ax = plt.subplots(figsize=(10, 4))
        df = df.sort_values(by=col)
        rolling_mean: Series = df[var].rolling(window=WINDOW_SIZE, center=True).mean()

        x_scale: str
        if df[col].quantile(0.95) / df[col].quantile(0.05) > 10:
            if df[col].min() <= 0:
                x_scale = "symlog"
            else:
                x_scale = "log"
        else:
            x_scale = "linear"

        y_scale: str
        if rolling_mean.quantile(0.95) / rolling_mean.quantile(0.05) > 10:
            if rolling_mean.min() <= 0:
                y_scale = "symlog"
            else:
                y_scale = "log"
        else:
            y_scale = "linear"

        ax.plot(df[col], rolling_mean, color="blue")
        ax.set_xscale(x_scale)
        ax.set_yscale(y_scale)
        ax.set_xlabel(col)
        ax.set_ylabel(var)
        ax.set_xlim(df[col].min(), df[col].max())
        ax.set_title(f"{var} vs. {col}")

        fig.tight_layout()

        col_dir: str = os.path.join(OUTPUT_DIR, col)
        os.makedirs(col_dir, exist_ok=True)

        fig.savefig(os.path.join(col_dir, f"{var}_{col}.png"), dpi=200)

        plt.close(fig)

    return None


def plot_data(data: InputData) -> None:
    for var in data["stat_columns"]:
        plot_stat(data["comb_df"], var)


# =================== #


def main() -> None:
    data: InputData = load_data()
    plot_data(data)


if __name__ == "__main__":
    main()
