from typing import Final, Literal
import matplotlib.pyplot as plt

# ==== Types ==== #
CatchmentType = Literal["urban", "agricultural", "mixed", "undeveloped"]
# =============== #

# ==== Constants ==== #
FONT: Final[str] = "Cabin"
FIGURE_DPI: Final[int] = 200
TITLE_FONT_SIZE: Final[int] = 18
AXES_TITLE_FONT_SIZE: Final[int] = 16
# =================== #


def set_rc_params() -> None:
    plt.rcParams["font.family"] = FONT
    plt.rcParams["figure.dpi"] = FIGURE_DPI
    plt.rcParams["axes.titlelocation"] = "left"
    plt.rcParams["legend.fontsize"] = 16
    plt.rcParams["axes.titlesize"] = TITLE_FONT_SIZE
    plt.rcParams["axes.labelsize"] = AXES_TITLE_FONT_SIZE


def get_palette() -> dict[CatchmentType, str]:
    """
    Return a color palette for each of the catchment types
    """
    return {
        "urban": "indianred",
        "agricultural": "darkgoldenrod",
        "undeveloped": "forestgreen",
        "mixed": "cornflowerblue",
    }


def get_name_map() -> dict[CatchmentType, str]:
    """
    Return a dict containing the names of each of the catchment types
    """
    return {
        "urban": "Urban",
        "agricultural": "Agricultural",
        "mixed": "Mixed",
        "undeveloped": "Undeveloped",
    }


def get_feature_palette() -> dict[str, str]:
    return {
        "Event": "#4FC3F7",
        "Hydroclimate": "#01579B",
        "Geology": "#C56755",
        "Land Cover/Land Use": "#B71C1C",
        "Soils": "#FFCC80",
        "Topographic": "#FF7043",
    }
