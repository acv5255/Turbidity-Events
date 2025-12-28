"""
Author: Andrew Vierbicher
Date: 2025-08-28
Purpose: The purpose of this script is to plot the turbidity statistics on a map of the conterminous United States
"""

import os
from typing import Final, TypedDict
from geopandas import GeoDataFrame  # type: ignore
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, SymLogNorm, LogNorm
import data.catchment_attributes as attrs
import utils.plotting as pg


# ==== Types ==== #
class InputData(TypedDict):
    site_data: GeoDataFrame
    plot_cols: list[str]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/turb_statistics/maps"
PLOT_COLS: Final[list[str]] = [
    "mean_turbidity",
    "median_turbidity",
    "iqr",
    "std",
    "log_std",
    "diff_1_99",
    "log_cov",
]
CBAR_LABELS: Final[dict[str, str]] = {
    "mean_turbidity": "Turbidity (FNU)",
    "median_turbidity": "Turbidity (FNU)",
    "iqr": "Turbidity (FNU)",
    "std": "Turbidity (FNU)",
    "log_std": r"Turbidity ($\ln[FNU]%)",
    "diff_1_99": "Turbidity (FNU)",
    "log_cov": "[-]",
}
COLOR_MAP_NAME: Final[str] = "Reds"
POINT_ALPHA: Final[float] = 0.8
LINE_WIDTH: Final[float] = 0.25
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    site_gdf: GeoDataFrame = attrs.selected_sub_sites()
    turb_df = attrs.turbidity_stats()

    data_gdf: GeoDataFrame = site_gdf.merge(
        turb_df, left_on="site_no", right_index=True, how="inner"
    )

    data_gdf["log_cov"] = data_gdf["log_mean_turbidity"] / data_gdf["log_std"]
    print(f"Data shape: {data_gdf.shape}")

    return {"site_data": data_gdf, "plot_cols": PLOT_COLS}


def plot_data(data: InputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    gdf: GeoDataFrame = data["site_data"]
    names = attrs.turbidity_statistic_names()
    names["log_cov"] = "Coeff. of Variation of Log(T)"
    pg.set_rc_params()

    for col in data["plot_cols"]:
        fig: Figure
        ax: Axes
        fig, ax = pg.state_outlines.get_states_outline_figure()

        plot_ser = gdf[col]
        norm: Normalize | SymLogNorm | LogNorm
        norm = Normalize(vmin=plot_ser.quantile(0.1), vmax=plot_ser.quantile(0.9))
        if plot_ser.max() - plot_ser.min() / plot_ser.median() > 10:
            if plot_ser.min() > 0:
                norm = LogNorm(vmin=plot_ser.min(), vmax=plot_ser.max())
            else:
                norm = SymLogNorm(
                    linthresh=1e-3,
                    vmin=plot_ser.min(),
                    vmax=plot_ser.max(),
                )

        vals = ax.scatter(
            gdf.geometry.x,
            gdf.geometry.y,
            c=gdf[col],
            norm=norm,
            cmap=COLOR_MAP_NAME,
            alpha=POINT_ALPHA,
            edgecolors="black",
            linewidths=LINE_WIDTH,
        )
        cbar = fig.colorbar(vals, ax=ax, orientation="vertical", norm=norm)
        cbar.set_label(CBAR_LABELS[col])

        ax.xaxis.set_visible(False)
        ax.yaxis.set_visible(False)

        ax.set_title(names[col])

        fig.tight_layout()
        fig.set_figwidth(11)

        fig.savefig(
            os.path.join(OUTPUT_DIR, f"{col}.png"),
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


# =================== #


def main():
    data = load_data()
    plot_data(data)


if __name__ == "__main__":
    main()
