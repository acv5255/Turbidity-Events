"""
Author: Andrew Vierbicher
Date: 2025-09-09
Purpose: The purpose of this script is to plot the turbidity median
and central 98% range.
"""

from typing import TypedDict, Final
import os

import data.catchment_attributes as attrs
import data.hydrologic_events as events
import utils.plotting as pg
from pandas import DataFrame
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import seaborn as sns


# ==== Types ==== #
class InputData(TypedDict):
    site_data: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/turb_statistics"
OUTPUT_FILE_NAME_SVG: Final[str] = os.path.join(OUTPUT_DIR, "turb_stats.svg")
OUTPUT_FILE_NAME_PDF: Final[str] = os.path.join(OUTPUT_DIR, "turb_stats.pdf")
OUTPUT_FILE_NAME_PNG: Final[str] = os.path.join(OUTPUT_DIR, "turb_stats.png")
HUE_ORDER: Final[list[str]] = ["undeveloped", "urban", "mixed", "agricultural"]
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    site_nos: list[str] = events.selected_sub_site_nos()
    catch_types = attrs.catchment_types()
    turb_df: DataFrame = attrs.turbidity_stats().merge(
        catch_types.to_frame("catchment_type"),
        left_index=True,
        right_index=True,
        how="inner",
    )

    return {"site_data": turb_df.loc[turb_df.index.isin(site_nos)]}


def plot_data(data: InputData) -> None:
    data_df: DataFrame = data["site_data"]

    pg.set_rc_params()
    fig: Figure
    axs: tuple[Axes, Axes]
    fig, axs = plt.subplots(ncols=2, nrows=1)
    sns.boxplot(
        data=data_df,
        x="catchment_type",
        y="median_turbidity",
        hue="catchment_type",
        palette=pg.get_palette(),
        ax=axs[0],
        whis=100,
        order=HUE_ORDER,
        hue_order=HUE_ORDER,
        linecolor="black",
        legend=True,
    )

    axs[0].set_yscale("symlog")
    axs[0].set_ylim(0, axs[0].get_ylim()[1])

    sns.boxplot(
        data=data_df,
        x="catchment_type",
        y="diff_1_99",
        hue="catchment_type",
        palette=pg.get_palette(),
        ax=axs[1],
        whis=100,
        order=HUE_ORDER,
        hue_order=HUE_ORDER,
        linecolor="black",
        legend=False,
    )
    axs[1].set_yscale("log")

    axs[0].set_ylabel("Median turbidity (FNU)", size=12)
    axs[1].set_ylabel("Central 98% range (FNU)", size=12)
    axs[0].set_xlabel("")
    axs[1].set_xlabel("")

    # axs[0].set_xticklabels(map(str.capitalize, HUE_ORDER), size=12)
    # axs[1].set_xticklabels(map(str.capitalize, HUE_ORDER), size=12)
    axs[0].set_xticklabels([])
    axs[1].set_xticklabels([])
    axs[0].xaxis.set_tick_params(which="both", length=0)
    axs[1].xaxis.set_tick_params(which="both", length=0)

    counts: dict[str, int] = {}
    for catch_type, df in data_df.groupby("catchment_type"):
        counts[catch_type] = df.index.nunique()  # type: ignore
    handles, labels = axs[0].get_legend_handles_labels()

    new_labels: list[str] = [f"{lbl.capitalize()} ({counts[lbl]})" for lbl in labels]
    print(f"New labels: {new_labels}")
    axs[0].get_legend().remove()  # type: ignore
    fig.legend(
        handles=handles,
        labels=new_labels,
        loc="upper center",
        ncols=2,
        bbox_to_anchor=(0.5, 1.25),
        frameon=False,
        labelspacing=0.1,
        columnspacing=0.25,
    )

    axs[0].spines[:].set_visible(False)
    axs[1].spines[:].set_visible(False)

    fig.set_figwidth(7)
    fig.set_figheight(2.75)
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(OUTPUT_FILE_NAME_SVG, bbox_inches="tight")
    fig.savefig(OUTPUT_FILE_NAME_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_FILE_NAME_PNG, bbox_inches="tight", dpi=300)

    plt.show()


    return


# =================== #


def main() -> None:
    in_data: InputData = load_data()
    plot_data(in_data)


if __name__ == "__main__":
    main()
