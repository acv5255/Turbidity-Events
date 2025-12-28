"""
Methods for plotting a hydrograph
"""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from pandas import DataFrame, Series

from .config import set_rc_params


def plot_hydrograph(
    df: DataFrame,
    q_col: str = "discharge",
    turb_col: str = "turbidity_fnu",
    ppt_col: str = "ppt_kg_m2",
) -> tuple[Figure, Axes]:
    """
    Create a hydrograph
    """
    set_rc_params()
    fig, ax = plt.subplots()

    ax.plot(df.index, df[q_col], label="Discharge", color="blue")
    ax.plot([], [], label="Turbidity", color="brown")
    ax2 = ax.twinx()
    ax2.plot(df.index, df[turb_col], color="brown")
    ax3 = ax.twinx()
    ax3.bar(df.index, df[ppt_col], color="black", alpha=0.75, width=0.025)
    ax.bar([], [], color="black", alpha=0.5)

    ax.set_ylabel("Discharge (mm/d)")
    ax2.set_ylabel("Turbidity (FNU)")
    ax3.set_ylabel("Precipitation (kg/m2/hr)")

    ax.set_xlim(df.index.min(), df.index.max())
    ax.set_ylim(0, 1.5 * df[q_col].max())
    ax2.set_ylim(0, 1.5 * df[turb_col].max())
    ax3.set_ylim(0, 2.5 * df[ppt_col].max())

    ax3.invert_yaxis()
    ax3.spines["right"].set_position(("outward", 43))
    fig.set_figwidth(8)
    fig.set_figheight(3)

    ax.legend(loc="best")
    fig.tight_layout()

    return fig, ax
