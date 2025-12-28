from dataclasses import dataclass
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
from pandas import DataFrame, Series
import data.turb_discharge_components as comp
from .config import set_rc_params


@dataclass
class CqFigure:
    fig: Figure
    ax: Axes
    df: DataFrame


def cq_plot_base(
    site_no: str, color="blue", size=3, alpha=0.25, linewidth=0
) -> CqFigure:
    """
    Produce the base CQ figure for a given site number
    """
    set_rc_params()
    fig: Figure = plt.figure()
    ax: Axes = fig.gca()

    df: DataFrame = comp.get_turb_site_components(site_no)

    ax.scatter(
        df["discharge"],
        df["turbidity_fnu"],
        s=size,
        linewidth=linewidth,
        c=color,
        alpha=alpha,
    )

    ax.set_xlabel("Discharge (mm/d)")
    ax.set_ylabel("Turbidity (FNU)")

    ax.set_xscale("log")
    ax.set_yscale("log")

    return CqFigure(fig, ax, df)


def cq_plot(
    params: Series,
    color="blue",
    size=3,
    alpha=0.25,
    linewidth=0,
    line_color: str = "black",
) -> CqFigure:
    """
    Produce the CQ figure for a given site number
    """
    site_no: str = params.name  # type: ignore
    data = cq_plot_base(
        site_no, color=color, size=size, alpha=alpha, linewidth=linewidth
    )

    a: float = 10 ** params["intercept"]
    b: float = params["slope"]

    xs = np.linspace(data.df["discharge"].min(), data.df["discharge"].max(), 100)
    ys = 10 ** params["intercept"] * xs ** params["slope"]

    lbl = f"T={round(a, 2)}Q^{round(b, 2)}, $R^2$={round(params['r_squared'], 2)}"

    data.ax.plot(xs, ys, color=line_color, label=lbl)
    data.ax.set_title(f"Turb-Discharge for site {site_no}")
    data.ax.legend()

    return data
