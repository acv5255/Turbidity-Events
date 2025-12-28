"""
Author: Andrew Vierbicher
Date: 2025-08-18
Purpose: The purpose of this script is to plot the locations of the stream gauges,
the average turbidity, and the catchment types used in this analysis
"""

import os
from typing import Final, TypedDict
import numpy as np
from geopandas import GeoDataFrame  # type: ignore
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
from pandas import Series, DataFrame
from matplotlib.lines import Line2D
import data.hydrologic_events as events
import data.catchment_attributes as attrs
from utils.plotting import (
    get_states_outline_figure,
    set_rc_params,
    get_palette,
    get_name_map,
    CatchmentType,
)


# ==== Types ==== #
class InputData(TypedDict):
    site_data: GeoDataFrame


# =============== #


# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/gage_locations"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "site_locations.png")
FIG_WIDTH: Final[int] = 8
MIN_SIZE: Final[float] = 1
MAX_SIZE: Final[float] = 100
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    site_gdf: GeoDataFrame = events.selected_sub_sites()
    site_nos: list[str] = events.selected_event_metrics().site_no.unique().tolist()
    catch_types: Series = attrs.catchment_types()
    turb_stats_df: DataFrame = attrs.turbidity_stats()

    catch_types.name = "catchment_type"
    site_gdf = site_gdf.merge(
        right=catch_types, left_on="site_no", right_index=True, how="inner"
    )
    site_gdf = site_gdf.merge(
        right=turb_stats_df, left_on="site_no", right_index=True, how="inner"
    )

    # Filter out sites with no or non-positive turbidity data for log scale
    site_gdf = site_gdf.dropna(subset=["median_turbidity"])
    site_gdf = site_gdf.loc[site_gdf.site_no.isin(site_nos)]
    site_gdf = site_gdf[site_gdf["median_turbidity"] > 0].copy()

    site_gdf["x"] = site_gdf.geometry.x
    site_gdf["y"] = site_gdf.geometry.y

    print(site_gdf.head())

    return {
        "site_data": site_gdf,
    }


def plot_data(in_data: InputData) -> None:
    set_rc_params()
    plt.rcParams["legend.fontsize"] = 12

    site_gdf: GeoDataFrame = in_data["site_data"]

    # Calculate marker size based on log-scaled median turbidity
    log_turb = np.log10(site_gdf["median_turbidity"])
    # Normalize to a suitable range for plotting
    min_log_turb = log_turb.min()
    max_log_turb = log_turb.max()
    site_gdf["plot_size"] = (
        (log_turb - min_log_turb) / (max_log_turb - min_log_turb)
    ) * (MAX_SIZE - MIN_SIZE) + MIN_SIZE

    fig: Figure
    ax: Axes
    fig, ax = get_states_outline_figure()

    palette = get_palette()
    names = get_name_map()

    catch_type: CatchmentType
    for catch_type, sub_gdf in site_gdf.groupby("catchment_type"):  # type: ignore
        sub_gdf.plot(
            ax=ax,
            c=palette[catch_type],
            linewidth=0.25,
            edgecolor="black",
            alpha=0.8,
            markersize=sub_gdf["plot_size"],
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Create custom legends
    # Legend for catchment type (colors)
    color_handles = [
        Line2D(
            [],
            [],
            marker="o",
            color="w",
            label=f"{names[ctype]} ({len(site_gdf[site_gdf.catchment_type == ctype])})",
            markerfacecolor=p,
            markersize=10,
        )
        for ctype, p in palette.items()
    ]
    leg1 = ax.legend(
        handles=color_handles, title=None, loc="lower left", frameon=False, fontsize=12
    )
    ax.add_artist(leg1)

    leg1.set_bbox_to_anchor((0.0, -0.05))

    # Legend for turbidity (sizes)
    turb_levels = [1, 10, 100]
    log_levels = np.log1p(turb_levels)
    size_levels = ((log_levels - min_log_turb) / (max_log_turb - min_log_turb)) * (
        MAX_SIZE - MIN_SIZE
    ) + MIN_SIZE

    size_handles = [
        plt.scatter([], [], s=s, c="gray", alpha=0.8, label=f"{t} FNU")
        for t, s in zip(turb_levels, size_levels)
    ]
    leg2 = ax.legend(
        handles=size_handles,
        title="Median Turbidity",
        loc="lower right",
        frameon=False,
        fontsize=12,
        title_fontsize=14,
    )
    leg2.set_bbox_to_anchor((1.0, 0))

    ax.spines[:].set_visible(False)

    fig.set_figwidth(FIG_WIDTH)
    ax.set_title("USGS Stream Gage Locations")

    fig.savefig(OUTPUT_FILE, dpi=400, bbox_inches="tight")

    plt.show()


# =================== #


def main() -> None:
    in_data = load_data()
    plot_data(in_data)


if __name__ == "__main__":
    main()
