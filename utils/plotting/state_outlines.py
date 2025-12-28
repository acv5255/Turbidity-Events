import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from geopandas import GeoDataFrame  # type: ignore
import data.input as input_data
from .config import set_rc_params


def get_states_outline_figure() -> tuple[Figure, Axes]:
    """
    Get a map of the conterminous United States in white with black outlines for the states
    """
    set_rc_params()

    state_gdf: GeoDataFrame = input_data.state_boundaries()

    ax: Axes = state_gdf.plot(
        facecolor="white", edgecolor="black", linewidth=1, zorder=0
    )
    fig: Figure = ax.figure  # type: ignore

    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)

    return fig, ax
