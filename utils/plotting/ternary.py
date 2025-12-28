from exceptiongroup import catch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, LogNorm, Normalize, SymLogNorm
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, ArrowStyle
from matplotlib.ticker import MultipleLocator
import mpltern  # type: ignore # noqa: F401
from mpltern import TernaryAxes
import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
import data.catchment_attributes as attrs
from .config import set_rc_params


# ==== Constants ==== #
urb_text_color: str = "Maroon"
undev_text_color: str = "#254117"
ag_text_color: str = "SaddleBrown"
# =================== #


def catchment_type_ternary(alpha: float = 0.25) -> tuple[Figure, TernaryAxes]:
    """
    Return a ternary axes with the catchment types delineated
    """

    set_rc_params()

    # Urban polygon
    urban_poly: NDArray = np.array([[100, 0, 0], [75, 25, 0], [25, 0, 75]]).T

    # Agricultural
    ag_poly: NDArray = np.array([[0, 100, 0], [5, 95, 0], [0, 50, 50]]).T

    # Undeveloped polygon
    undev_poly: NDArray = np.array(
        [
            [0, 0, 100],
            [5, 0, 95],
            [0, 25, 75],
        ]
    ).T

    mixed_poly: NDArray = np.array(
        [
            [75, 25, 0],
            [5, 95, 0],
            [0, 50, 50],
            [0, 25, 75],
            [5, 0, 95],
            [25, 0, 75],
        ]
    ).T

    # Start of arrows in barycentric coordinates.
    ta = np.array([0.1, -0.1, 1.1])
    la = np.array([1.1, 0.1, -0.1])
    ra = np.array([-0.1, 1.1, 0.1])

    # End of arrows in barycentric coordinates.
    tb = np.array([1.0, -0.1, 0.1])
    lb = np.array([0.1, 1.0, -0.1])
    rb = np.array([-0.1, 0.1, 1.0])

    ax: TernaryAxes = plt.subplot(projection="ternary", ternary_sum=100.0)  # type: ignore
    ax.fill(
        undev_poly[0],
        undev_poly[1],
        undev_poly[2],
        color="forestgreen",
        alpha=alpha,
        label="Undeveloped",
    )
    ax.fill(
        urban_poly[0],
        urban_poly[1],
        urban_poly[2],
        color="indianred",
        alpha=alpha,
        label="Urban",
    )
    ax.fill(
        ag_poly[0],
        ag_poly[1],
        ag_poly[2],
        color="darkgoldenrod",
        alpha=alpha,
        label="Agricultural",
    )
    ax.fill(
        mixed_poly[0],
        mixed_poly[1],
        mixed_poly[2],
        color="cornflowerblue",
        alpha=alpha,
        label="Mixed-use",
    )
    ax.taxis.set_major_locator(MultipleLocator(10))
    ax.raxis.set_major_locator(MultipleLocator(10))
    ax.laxis.set_major_locator(MultipleLocator(10))
    ax.grid()

    # Create arrows
    f = ax.transAxesProjection.transform
    arrowstyle = ArrowStyle("simple", head_length=10, head_width=5)
    kwargs_arrow = {
        "transform": ax.transAxes,  # Used with ``ax.transAxesProjection``
        "arrowstyle": arrowstyle,
        "linewidth": 1,
        "clip_on": False,  # To plot arrows outside triangle
        "zorder": -10,  # Very low value not to hide e.g. tick labels.
    }

    # Urban Arrow
    urban_arrow = FancyArrowPatch(
        f(ta),  # type: ignore
        f(tb),  # type: ignore
        ec=urb_text_color,
        fc=urb_text_color,
        **kwargs_arrow,
    )
    ag_arrow = FancyArrowPatch(
        f(la),  # type: ignore
        f(lb),  # type: ignore
        ec=ag_text_color,
        fc=ag_text_color,
        **kwargs_arrow,
    )
    undev_arrow = FancyArrowPatch(
        f(ra),  # type: ignore
        f(rb),  # type: ignore
        ec=undev_text_color,
        fc=undev_text_color,
        **kwargs_arrow,
    )

    ax.add_patch(urban_arrow)
    ax.add_patch(ag_arrow)
    ax.add_patch(undev_arrow)

    # Add axis labels
    kwargs_label = {
        "transform": ax.transTernaryAxes,  # type: ignore
        "backgroundcolor": "w",
        "ha": "center",
        "va": "center",
        "rotation_mode": "anchor",
        "zorder": -9,  # A bit higher on arrows, but still lower than others.
    }

    tpos = (ta + tb) * 0.5
    lpos = (la + lb) * 0.5
    rpos = (ra + rb) * 0.5

    ax.text(*tpos, "Urban", color=urb_text_color, rotation=-60, **kwargs_label)  # type: ignore
    ax.text(*lpos, "Agricultural", color=ag_text_color, rotation=60, **kwargs_label)  # type: ignore
    ax.text(*rpos, "Undeveloped", color=undev_text_color, rotation=0, **kwargs_label)  # type: ignore

    ax.legend(title="Catchment Type", bbox_to_anchor=(0.8, 0.8))
    fig: Figure = ax.figure  # type: ignore
    ax.set_title("Catchment types", x=0.0, y=1)
    fig.tight_layout()

    return fig, ax


def plot_ternary(
    df: DataFrame,
    plot_col: str,
    bg_alpha: float = 0.25,
    point_alpha: float = 0.8,
    color_map: str | Colormap = "viridis",
    point_sizes: int | str = 10,
    title: str | None = None,
    cbar_label: str = "Turbidity (FNU)",
) -> tuple[Figure, TernaryAxes]:
    """
    Plot the data on a ternary axis
    """
    fig, ax = catchment_type_ternary(alpha=bg_alpha)

    vmin = df[plot_col].quantile(0.05)
    vmax = df[plot_col].quantile(0.95)

    norm: Normalize | LogNorm | SymLogNorm
    if vmax / (vmin + 0.0001) > 10:
        if df[plot_col].min() <= 0:
            norm = SymLogNorm(linthresh=0.01, vmin=vmin, vmax=vmax)
        else:
            norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = Normalize(vmin, vmax)

    sm = ScalarMappable(cmap=color_map, norm=norm)

    ax.scatter(
        df["percent_urban"],  # type: ignore
        df["percent_agricultural"],  # type: ignore
        df["percent_undeveloped"],  # type: ignore
        c=df[plot_col],
        cmap=color_map,
        alpha=point_alpha,
        s=point_sizes if isinstance(point_sizes, (int, float)) else df[plot_col],  # type: ignore
        linewidth=0,
        norm=norm,
    )

    fig.colorbar(
        sm,
        ax=ax,
        label=cbar_label,
        panchor=(0.5, 0.5),
    )

    if title is not None:
        ax.set_title(title, x=-0.2, y=1.2)
    fig.tight_layout()

    return fig, ax
