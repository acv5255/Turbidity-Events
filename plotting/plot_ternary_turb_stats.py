"""
Author: Andrew Vierbicher
Date: 2025-08-21
Purpose: The purpose of this script is to plot the turbidity statistics
on ternary figures to understand how human development influences
each of these metrics
"""

from typing import Final, TypedDict
import os
from matplotlib import pyplot as plt
from pandas import DataFrame
import data.catchment_attributes as attrs
import utils.plotting as pg


# ==== Types ==== #
class InputData(TypedDict):
    data_df: DataFrame
    variables: list[str]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/turb_statistics/ternary"
POINT_SIZE: Final[int] = 35
COLOR_MAP: Final[str] = "Grays"
BACKGROUND_ALPHA: Final[float] = 0.5
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    attr_df: DataFrame = attrs.relevant_attributes()
    lu_df: DataFrame = attrs.land_use_components()
    turb_df: DataFrame = attrs.turbidity_stats()

    comb_df = attr_df.merge(
        lu_df, left_index=True, right_index=True, how="inner"
    ).merge(turb_df, left_index=True, right_index=True, how="inner")

    comb_df = comb_df.loc[comb_df.index.isin(attrs.selected_sub_site_nos())]

    variables = turb_df.columns.tolist()

    return {"data_df": comb_df, "variables": variables}


def plot_data(data: InputData) -> None:
    var_names = attrs.turbidity_statistic_names()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for var in data["variables"]:
        fig, ax = pg.plot_ternary(
            data["data_df"],
            var,
            title=var_names[var],
            point_sizes=POINT_SIZE,
            bg_alpha=BACKGROUND_ALPHA,
            color_map=COLOR_MAP,
        )

        ax.set_tlabel("Urban")
        ax.set_llabel("Agricultural")
        ax.set_rlabel("Undeveloped")
        fig.tight_layout()

        fig.savefig(os.path.join(OUTPUT_DIR, f"{var}.png"), dpi=200)
        plt.close(fig)


# =================== #


def main() -> None:
    data = load_data()
    plot_data(data)


if __name__ == "__main__":
    main()
