"""
Author: Andrew Vierbicher
Date: 2025-08-20
Purpose: The purpose of this script is to plot the turbidity metrics on the Budyko curve
"""

from typing import Final, TypedDict
import os
from matplotlib.cm import ScalarMappable
import numpy as np
from rich.traceback import install

from pandas import DataFrame, Series
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, SymLogNorm

from data.catchment_attributes import (
    budyko_data,
    BudykoData,
    turbidity_statistic_names,
    turbidity_stats,
    selected_sub_site_nos,
)
from utils.plotting import set_rc_params

install()


# ==== Types ==== #
class InputData(TypedDict):
    data_df: DataFrame
    variables: list[str]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/budyko/turbidity_metrics"
COLOR_MAP: Final[str] = "cividis"
FIG_WIDTH: Final[int] = 8
FIG_HEIGHT: Final[int] = 4
NUM_BINS: Final[int] = 25
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    budyko: BudykoData = budyko_data()
    turb_df: DataFrame = turbidity_stats()

    site_nos: set[str] = set(budyko["aridity_index"].index.tolist()).union(
        turb_df.index.tolist()
    )

    turb_df = turb_df.loc[turb_df.index.isin(site_nos)].sort_index()
    variables: list[str] = turb_df.columns.tolist()
    aridity_index: Series = (
        budyko["aridity_index"]
        .loc[budyko["aridity_index"].index.isin(site_nos)]
        .sort_index()
    )

    evaporative_index: Series = (
        budyko["evaporative_index"]
        .loc[budyko["evaporative_index"].index.isin(site_nos)]
        .sort_index()
    )

    data_df = pd.concat([turb_df, aridity_index, evaporative_index], axis=1)
    data_df = data_df.loc[data_df.index.isin(selected_sub_site_nos())]

    return {"data_df": data_df, "variables": variables}


def plot_variable(df: DataFrame, variable: str, name: str) -> None:
    fig: Figure = plt.figure()

    ax: Axes = fig.gca()

    # Create the Budyko figure
    col: Series = df[variable]
    vmin = col.quantile(0.05)
    vmax = col.quantile(0.95)

    norm: Normalize | LogNorm | SymLogNorm
    if vmax / (vmin + 0.0001) > 10:
        if col.min() <= 0:
            norm = SymLogNorm(linthresh=0.01, vmin=vmin, vmax=vmax)
        else:
            norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = Normalize(vmin, vmax)

    sm = ScalarMappable(cmap=COLOR_MAP, norm=norm)

    sns.scatterplot(
        data=df,
        x="aridity_index",
        y="evaporative_index",
        hue=col,
        palette=COLOR_MAP,
        hue_norm=norm,
        linewidth=0,
        alpha=0.8,
        legend=False,
        ax=ax,
    )

    fig.colorbar(sm, ax=ax, label="Turbidity (FNU)")

    xs = np.linspace(0.001, 2.25, 1000)
    ys = 1 / (1 + (1 / xs) ** 2) ** 0.5

    ax.plot(
        [0, 1, 10],
        [0, 1, 1],
        color="black",
        linestyle="--",
        zorder=0,
        label="Water-Energy Limit",
    )
    ax.plot(xs, ys, color="black", zorder=0, label="Turc-Pike Line")

    fig.set_figwidth(FIG_WIDTH)
    fig.set_figheight(FIG_HEIGHT)

    ax.set_xlabel("Aridity Index")
    ax.set_ylabel("Evaporative Index")
    ax.set_title(name)
    ax.set_xlim(0, 2.25)
    ax.set_ylim(0, 1.25)
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUTPUT_DIR, f"{variable}.png"), dpi=200)
    plt.close(fig)

    return


def plot_data(data: InputData) -> None:
    set_rc_params()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    names: dict[str, str] = turbidity_statistic_names()

    for col in data["variables"]:
        plot_variable(data["data_df"], col, names[col])


# =================== #


def main() -> None:
    in_data = load_data()
    plot_data(in_data)


if __name__ == "__main__":
    main()
