"""
This file contains a function function for plotting the hydrologic components of a turbidity time series
"""

from typing import Final
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from pandas import DataFrame, Series

from .config import set_rc_params

# ==== Constants ==== #
BASEFLOW_COLOR: Final[str] = "#253D5B"
RUNOFF_COLOR: Final[str] = "#FCA311"
RATIO_COLOR: Final[str] = "#BA2D0B"
# =================== #


# ==== Functions ==== #
def plot_components(
    df: DataFrame,
    baseflow_color: str = BASEFLOW_COLOR,
    runoff_color: str = RUNOFF_COLOR,
    ratio_color: str = RATIO_COLOR,
    fill_alpha: float = 0.25,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """
    Plot the components of a turbidity time series
    """
    set_rc_params()

    fig: Figure = plt.figure(figsize=(12, 3))
    ax: Axes = fig.gca()

    x_min = df.index.min()
    x_max = df.index.max()

    y_max = df["discharge"].max()

    # Plot the actual data
    baseflow: Series = df["baseflow"]
    runoff: Series = df["runoff"]
    ratio: Series = df["ratio"]

    ax.fill_between(
        df.index,
        0,
        baseflow,
        label="Baseflow",
        color=baseflow_color,
        linewidth=1.5,
        alpha=fill_alpha,
    )

    ax.fill_between(
        df.index,
        baseflow,
        baseflow + runoff,
        label="Runoff",
        color=runoff_color,
        linewidth=1.5,
        alpha=fill_alpha,
    )

    ax.plot(
        df.index,
        baseflow,
        label="Baseflow",
        color=baseflow_color,
        linewidth=1.5,
    )

    ax.plot(
        df.index,
        baseflow + runoff,
        label="Runoff",
        color=runoff_color,
        linewidth=1.5,
    )

    ax2 = ax.twinx()
    ax2.plot(
        df.index,
        ratio,
        label="Ratio",
        color=ratio_color,
        linewidth=1.5,
    )

    ax.set_ylabel("Discharge (mm/d)")
    ax2.set_ylabel("Ratio")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 1.25 * y_max)
    ax2.set_ylim(0, 1.25 * ratio.max())

    return fig, ax


# =================== #
