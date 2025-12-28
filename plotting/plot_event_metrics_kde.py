"""
Author: Andrew Vierbicher
Date: 2025-08-18
Purpose: The purpose of this script is to plot the distributions of each of the event metrics. The metrics
are plotted as both KDE plots and box plots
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
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "metric_distributions.png")
METRICS_TO_PLOT: Final[list[str]] = [
    "init_turb",
    "max_turb",
    "turb_increase",
    "init_discharge",
    "max_discharge",
    "discharge_increase",
    "max_ppt",
    "tot_ppt",
    "event_length_hours",
]
LOG_SCALE_METRICS: Final[list[str]] = [
    "init_turb",
    "max_turb",
    "turb_increase",
    "init_discharge",
    "max_discharge",
    "discharge_increase",
    "max_ppt",
    "tot_ppt",
]
TURBIDITY_METRICS: Final[list[str]] = [
    "init_turb",
    "max_turb",
    "turb_increase",
]
METRIC_NAMES: Final[dict[str, str]] = {
    "init_turb": "Initial Turbidity (FNU)",
    "max_turb": "Max Turbidity (FNU)",
    "turb_increase": "Turbidity Resp. (FNU)",
    "init_discharge": "Initial Discharge (mm/d)",
    "max_discharge": "Max Discharge (mm/d)",
    "discharge_increase": "Discharge Resp. \n(mm/d)",
    "hysteresis_index": "Hysteresis Index",
    "max_ppt": "Max Precip. (mm/hr)",
    "tot_ppt": "Total Precip. (mm/hr)",
    "event_length_hours": "Event Length (hours)",
}
NUM_EVENTS: dict[str, int] = {
    "Urban": 20016,
    "Agricultural": 564,
    "Undeveloped": 5182,
    "Mixed": 18456,
}
FIG_WIDTH: Final[int] = 8
FIG_HEIGHT: Final[int] = 6
KDE_ALPHA: Final[float] = 0.15
DISTRIBUTION_LINEWIDTH: Final[float] = 1.5
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    """Loads selected event metrics and merges with catchment types."""
    event_df = events.selected_event_metrics()
    catch_types = attrs.catchment_types()
    catch_types.name = "catchment_type"

    merged_df = pd.merge(event_df, catch_types, on="site_no", how="inner")
    return {"event_df": merged_df}


def plot_data(in_data: InputData) -> None:
    """Plots KDE distributions for each event metric, colored by catchment type."""
    set_rc_params()
    df: DataFrame = in_data["event_df"]
    palette: dict[CatchmentType, str] = get_palette()
    name_map: dict[CatchmentType, str] = get_name_map()

    # Define the order of metrics for the specific layout
    discharge_metrics: list[str] = [
        "init_discharge",
        "max_discharge",
        "discharge_increase",
    ]
    turbidity_metrics: list[str] = ["init_turb", "max_turb", "turb_increase"]

    other_metrics: list[str] = [
        "max_ppt",
        "tot_ppt",
        "event_length_hours",
    ]

    # Create figure with GridSpec for a custom subplot layout
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    # 4 rows, 2 columns. hspace is vertical spacing between subplots.
    gs = GridSpec(3, 3, figure=fig, hspace=0.85, wspace=0.2)

    # Helper function to plot a single metric to avoid code repetition
    def _plot_single_metric(ax: Axes, metric: str) -> None:
        plot_df = df.copy()

        if metric in LOG_SCALE_METRICS:
            plot_df = plot_df[plot_df[metric] > 0]
            ax.set_xscale("log")

        if metric in TURBIDITY_METRICS:
            plot_df = plot_df[plot_df[metric] >= 0.01]

        if metric == "event_length_hours":
            plot_df = plot_df[plot_df[metric] <= 200]
            print(plot_df[metric].describe())

        # Plot without legend; we will create a single figure-level legend later
        sns.kdeplot(
            data=plot_df,
            x=metric,
            hue="catchment_type",
            hue_order=list(palette.keys()),
            palette=palette,
            ax=ax,
            fill=False,
            common_norm=False,
            legend=False,
            alpha=1,
            linewidth=DISTRIBUTION_LINEWIDTH,
        )

        if metric in TURBIDITY_METRICS:
            current_xlim = ax.get_xlim()
            ax.set_xlim(left=0.01, right=current_xlim[1])

        ax.set_xlabel(METRIC_NAMES.get(metric, metric), size=14)
        ax.spines[:].set_visible(False)
        # ax.set_xlabel("Value")

    # --- Plotting Grid ---
    # Left column: Discharge metrics
    ax_discharge_list: list[Axes] = []
    for i, metric in enumerate(discharge_metrics):
        ax = fig.add_subplot(gs[i, 0])
        _plot_single_metric(ax, metric)
        ax.set_ylabel("Density")
        ax_discharge_list.append(ax)

    # Center column: Turbidity metrics
    for i, metric in enumerate(turbidity_metrics):
        # Share the Y-axis with the corresponding plot on the left
        ax = fig.add_subplot(gs[i, 1], sharey=ax_discharge_list[i])
        _plot_single_metric(ax, metric)
        ax.set_ylabel("")  # Remove redundant y-label
        # plt.setp(ax.get_yticklabels(), visible=False)  # Remove redundant y-tick labels

    # Right column: Other metrics
    for i, metric in enumerate(other_metrics):
        # Share the Y-axis with the corresponding plot on the left
        if metric != "event_length_hours":
            ax = fig.add_subplot(gs[i, 2], sharey=ax_discharge_list[i])
        else:
            ax = fig.add_subplot(gs[i, 2])
        _plot_single_metric(ax, metric)
        ax.set_ylabel("")  # Remove redundant y-label

        if metric == "event_length_hours":
            ax.set_xlim(-10, 200)

    # Bottom row: Hysteresis index, spanning both columns
    # ax_hyst = fig.add_subplot(gs[3, :])
    # _plot_single_metric(ax_hyst, hysteresis_metric)
    # ax_hyst.set_ylabel("Density")

    # --- Legend and Final Touches ---
    # Create a shared legend for the whole figure
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[ctype]) for ctype in palette]  # type: ignore
    labels = [name_map[ctype] for ctype in palette]
    new_labels = [f"{lbl} ({NUM_EVENTS[lbl]})" for lbl in labels]
    fig.legend(
        handles,
        new_labels,
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    print(f"Saved event metric distribution plot to {OUTPUT_FILE}")


# =================== #


def main() -> None:
    """Main workflow to load and plot data."""
    in_data = load_data()
    plot_data(in_data)


if __name__ == "__main__":
    main()
    plt.show()
