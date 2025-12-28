from cProfile import label
from dataclasses import dataclass
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from pandas import Series
from pyparsing import line
import scipy.stats as st

from .config import set_rc_params


# ==== Types ==== #
@dataclass
class TurbDistFigure:
    """
    The components of a figure displaying how well a turbidity distribution fits a normal curve
    """

    fig: Figure
    ax: Axes
    turb_mean: float  # Mean value of the turbidity distribution
    turb_std: float  # Standard deviation of the turbidity distribution
    median: float
    pctl_16: float
    pctl_84: float


# =============== #


def turb_dist_comparison(
    turb: Series, log_scale: bool = True, num_bins: int = 100, num_std: int = 3
) -> TurbDistFigure:
    """Compare the turbidity distribution to a normal distribution"""
    set_rc_params()
    fig: Figure
    turb_ax: Axes

    if log_scale:
        turb = turb.map(lambda x: np.log10(x + 1)).dropna()
    else:
        turb = turb.dropna()

    turb.replace([np.inf, -np.inf], np.nan, inplace=True)
    turb = turb.dropna()

    turb_mean: float = turb.mean()
    turb_std: float = turb.std()
    pctl_16: float = turb.quantile(0.159)
    pctl_84: float = turb.quantile(0.841)
    median: float = turb.median()

    norm = st.norm(loc=turb_mean, scale=turb_std)
    x_min: float = turb_mean - 3 * turb_std
    x_max: float = turb_mean + 3 * turb_std
    xs: np.ndarray = np.linspace(x_min, x_max, 1000)
    ys: np.ndarray = norm.pdf(xs)

    fig = plt.figure()
    turb_ax = fig.gca()

    turb.hist(ax=turb_ax, bins=num_bins, density=True, alpha=0.75)
    turb_ax.plot(xs, ys, color="red", label="Normal Distribution")
    turb_ax.set_xlim(x_min, x_max)

    turb_ax.axvline(turb_mean, color="blue", linestyle="--", label="Mean")
    turb_ax.axvline(
        turb_mean + turb_std, color="green", linestyle="--", label=r"+1$\sigma$"
    )
    turb_ax.axvline(
        turb_mean - turb_std, color="orange", linestyle="--", label=r"-1$\sigma$"
    )

    turb_ax.axvline(median, color="blue", linestyle="dotted", label="Median")
    turb_ax.axvline(
        pctl_16, color="orange", linestyle="dotted", label="16th Percentile"
    )
    turb_ax.axvline(pctl_84, color="green", linestyle="dotted", label="84th Percentile")

    turb_ax.legend()
    if log_scale:
        turb_ax.set_xlabel("Log10 Turbidity (FNU)")
    else:
        turb_ax.set_xlabel("Mean Turbidity (FNU)")

    turb_ax.set_ylabel("Probability Density")

    turb_ax.set_title("Distribution comparison")

    fig.tight_layout()

    return TurbDistFigure(fig, turb_ax, turb_mean, turb_std, median, pctl_16, pctl_84)
