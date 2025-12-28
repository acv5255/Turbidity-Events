import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
from pandas import DataFrame, Series

from .config import set_rc_params


def plot_hysteresis(
    df: DataFrame,
    q_col: str = "discharge",
    turb_col: str = "turbidity_fnu",
    normalize: bool = True,
) -> tuple[Figure, Axes]:
    """
    Create a hysteresis plot
    """
    set_rc_params()
    fig, ax = plt.subplots()

    q: Series = df[q_col]
    turb: Series = df[turb_col]

    if normalize:
        q = (q - q.min()) / (q.max() - q.min())
        turb = (turb - turb.min()) / (turb.max() - turb.min())

    dx = np.diff(q.to_numpy())
    dy = np.diff(turb.to_numpy())

    x_arrows = q.to_numpy()[:-1]
    y_arrows = turb.to_numpy()[:-1]

    ax.scatter(q, turb, c="black")

    ax.quiver(
        x_arrows,
        y_arrows,
        dx,
        dy,
        color="black",
        angles="xy",
        scale_units="xy",
        scale=1,
    )

    if normalize:
        ax.set_xlabel("Normalized Discharge")
        ax.set_ylabel("Normalized Turbidity")
    else:
        ax.set_xlabel("Discharge (mm/d)")
        ax.set_ylabel("Turbidity (FNU)")

    return fig, ax
