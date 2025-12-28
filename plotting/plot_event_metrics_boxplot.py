"""
Author: Andrew Vierbicher
Date: 2025-08-18
Purpose: The purpose of this script is to plot the distributions of each of the event metrics. The metrics
are plotted box plots
The metrics to plot are:
- max_turb
- turb_increase
- init_turb
- max_discharge
- discharge_increase
- init_discharge
- hysteresis_index
"""

import os
from typing import Final, TypedDict
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import seaborn as sns
from matplotlib.gridspec import GridSpec
from rich.traceback import install
import data.hydrologic_events as events
import data.catchment_attributes as attrs
from utils.plotting import set_rc_params, get_palette, get_name_map
from utils.plotting.config import CatchmentType

install()


# ==== Types ==== #
class InputData(TypedDict):
    event_df: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/event_metrics"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "metric_distributions_boxplot.png")
METRICS_TO_PLOT: Final[list[str]] = [
    "max_turb",
    "turb_increase",
    "init_turb",
    "max_discharge",
    "discharge_increase",
    "init_discharge",
    "hysteresis_index",
]
LOG_SCALE_METRICS: Final[list[str]] = [
    "max_turb",
    "turb_increase",
    "init_turb",
    "max_discharge",
    "discharge_increase",
    "init_discharge",
]
TURBIDITY_METRICS: Final[list[str]] = [
    "max_turb",
    "turb_increase",
    "init_turb",
]
METRIC_NAMES: Final[dict[str, str]] = {
    "max_turb": "Max Turbidity",
    "turb_increase": "Turbidity Increase",
    "init_turb": "Initial Turbidity",
    "max_discharge": "Max Discharge",
    "discharge_increase": "Discharge Increase",
    "init_discharge": "Initial Discharge",
    "hysteresis_index": "Hysteresis Index",
}

METRIC_UNITS: Final[dict[str, str]] = {
    "max_turb": "Max Turbidity (FNU)",
    "turb_increase": "Turbidity Increase (FNU)",
    "init_turb": "Initial Turbidity (FNU)",
    "max_discharge": "Max Discharge (mm/d)",
    "discharge_increase": "Discharge Increase (mm/d)",
    "init_discharge": "Initial Discharge (mm/d)",
    "hysteresis_index": "Hysteresis Index",
}
FIG_WIDTH: Final[int] = 8
FIG_HEIGHT: Final[int] = 10
KDE_ALPHA: Final[float] = 0.15
DISTRIBUTION_LINEWIDTH: Final[float] = 0.25
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    """Loads selected event metrics and merges with catchment types."""
    event_df = events.selected_event_metrics()
    catch_types = attrs.catchment_types()
    catch_types.name = "catchment_type"

    merged_df = pd.merge(event_df, catch_types, on="site_no", how="inner")

    plt.rcParams["axes.titlesize"] = 16

    return {"event_df": merged_df}


def plot_var(df: DataFrame, var: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.boxplot(
        data=df,
        x="catchment_type",
        y=var,
        palette=get_palette(),
        hue="catchment_type",
        ax=ax,
        showfliers=False,
        width=0.8,
        legend=False,
        log_scale=var in LOG_SCALE_METRICS,
    )

    ax.set_ylabel(METRIC_UNITS.get(var, var))
    ax.set_title(f"{METRIC_NAMES.get(var, var)} by Catchment Type")

    return fig, ax


def plot_data(in_data: InputData) -> None:
    """Plots KDE distributions for each event metric, colored by catchment type."""
    set_rc_params()
    df: DataFrame = in_data["event_df"]

    # Create figure with GridSpec for a custom subplot layout
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for metric in METRICS_TO_PLOT:
        fig, ax = plot_var(df, metric)
        fig.savefig(
            os.path.join(OUTPUT_DIR, f"{metric}_box.png"), dpi=300, bbox_inches="tight"
        )
        plt.close(fig)
    print(f"Saved event metric distribution plot to {OUTPUT_FILE}")


# =================== #


def main() -> None:
    """Main workflow to load and plot data."""
    in_data = load_data()
    plot_data(in_data)


if __name__ == "__main__":
    main()
