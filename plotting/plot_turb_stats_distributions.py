"""
Author: Andrew Vierbicher
Date: 2025-08-21
Purpose: The purpose of this script is to plot each of the turbidity metrics for each of the catchment types
in box plots and KDE plots
"""

import os
from typing import TypedDict, Final
import pandas as pd
from pandas import DataFrame, Series
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import data.catchment_attributes as attrs
import utils.plotting as pg


# ==== Types ==== #
class InputData(TypedDict):
    data_df: DataFrame
    plot_cols: list[str]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/turb_statistics"
KDE_DIR: Final[str] = os.path.join(OUTPUT_DIR, "catchment_type_kde")
BOXPLOT_DIR: Final[str] = os.path.join(OUTPUT_DIR, "catchment_type_boxplot")
PLOT_COLUMNS: Final[list[str]] = [
    "iqr",
    "mean_turbidity",
    "log_mean_turbidity",
    "log_std",
    "median_turbidity",
    "std",
    "diff_1_99",
    "diff_1_99_norm",
    "diff_001_999",
    "diff_001_999_norm",
    "iqr_norm",
    "log_cov",
    "qcd",
]
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    site_nos: list[str] = attrs.selected_sub_site_nos()
    turb_df: DataFrame = attrs.turbidity_stats().copy()
    turb_df["iqr_norm"] = turb_df["iqr"] / turb_df["median_turbidity"]
    turb_df["log_cov"] = turb_df["log_mean_turbidity"] / turb_df["log_std"]
    turb_df["qcd"] = (turb_df["pctl_75"] - turb_df["pctl_25"]) / (
        turb_df["pctl_75"] + turb_df["pctl_25"]
    )
    catch_types: Series = attrs.catchment_types()
    catch_types.name = "catchment_type"

    merged_df = pd.merge(
        turb_df, catch_types, left_index=True, right_index=True, how="inner"
    )

    merged_df.head()

    merged_df = merged_df.loc[merged_df.index.isin(attrs.selected_sub_site_nos())]

    merged_df = merged_df.loc[merged_df.index.isin(site_nos)]

    return {"data_df": merged_df, "plot_cols": PLOT_COLUMNS}


def plot_column(df: DataFrame, col: str) -> None:
    fig: Figure
    ax: Axes

    df["col"] = df[col].map(lambda x: max(x, 0.01))
    df = df.dropna(subset=[col])

    names: dict[str, str] = attrs.turbidity_statistic_names()
    names["log_cov"] = "Coeff. of Variation of Log(T)"
    names["iqr_norm"] = "IQR divided by median turbidity"
    names["qcd"] = "Quartile coefficient of dispersion"

    # Create the KDE plot
    ax = sns.kdeplot(
        data=df,
        x=col,
        hue="catchment_type",
        fill=True,
        alpha=0.25,
        common_norm=False,
        legend=False,
        linewidth=2.5,
        palette=pg.get_palette(),
        log_scale=True,
    )
    ax.set_title(names[col])
    ax.set_xlabel("Turbidity (FNU)")

    fig: Figure = ax.figure  # type: ignore
    fig.tight_layout()
    fig.savefig(os.path.join(KDE_DIR, f"{col}_kde.png"), dpi=300)
    plt.close(fig)

    # Create the box plot
    ax = sns.boxplot(
        data=df,
        x="catchment_type",
        y=col,
        palette=pg.get_palette(),
        hue="catchment_type",
        showfliers=False,
        width=0.8,
        legend=False,
        log_scale=True,
    )
    ax.set_title(names[col])
    ax.set_ylabel("Turbidity (FNU)")
    ax.set_xlabel("")

    fig: Figure = ax.figure  # type: ignore
    fig.tight_layout()
    fig.savefig(os.path.join(BOXPLOT_DIR, f"{col}_box.png"), dpi=300)
    plt.close(fig)


def plot_data(data: InputData) -> None:
    os.makedirs(KDE_DIR, exist_ok=True)
    os.makedirs(BOXPLOT_DIR, exist_ok=True)

    pg.set_rc_params()

    df: DataFrame = data["data_df"]

    for col in data["plot_cols"]:
        plot_column(df, col)


# =================== #


def main() -> None:
    data: InputData = load_data()
    plot_data(data)


if __name__ == "__main__":
    main()
