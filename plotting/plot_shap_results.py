"""
Author: Andrew Vierbicher
Date: 2025-08-25
Purpose: The purpose of this script is to plot the
SHAP results for each of the models
"""

from typing import TypedDict, Final
import os

import shap  # type: ignore
import data.turb_events_models as models
from data.turb_events_models import ModelTarget, ModelVariable
from utils.plotting import set_rc_params
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes


# ==== Types ==== #
class InputData(TypedDict):
    targets: list[ModelTarget]
    variables: list[ModelVariable]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "figures/shap_values"
VAR_MAP: dict[ModelVariable, str] = {
    "turb_increase": "Turbidity Increase",
}
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {
        "targets": models.MODEL_TARGETS,
        "variables": ["turb_increase"],
    }


def plot_variable(var: ModelVariable, target: ModelTarget) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model_result = models.model_result(target, var)
    shap_vals = model_result["sub_shap_values"]["shap_values"]

    ax: Axes = shap.plots.beeswarm(shap_vals, max_display=15, show=False)
    ax.set_xscale("symlog")
    fig: Figure = ax.figure  # type: ignore

    ax.set_title(f"{target.capitalize()} {VAR_MAP[var]}")

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{target}_{var}_beeswarm.png"), dpi=200)
    plt.close(fig)

    ax = shap.plots.bar(shap_vals, max_display=15, show=False)
    fig = ax.figure  # type: ignore
    ax.set_title(f"{target.capitalize()} {VAR_MAP[var]}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{target}_{var}_bar.png"), dpi=200)
    plt.close(fig)


def plot_data(in_data: InputData) -> None:
    set_rc_params()

    for target in in_data["targets"]:
        for variable in in_data["variables"]:
            plot_variable(variable, target)


# =================== #


def main() -> None:
    in_data = load_data()
    plot_data(in_data)


if __name__ == "__main__":
    main()
