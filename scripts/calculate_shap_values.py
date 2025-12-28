"""
Author: Andrew Vierbicher
Date: 2025-08-25
Purpose: The purpose of this script is to calculate the SHAP values for each of the given models
"""

import os
import pickle
from typing import TypedDict, Final
import data.turb_events_models as models
from data.turb_events_models import ModelTarget, ModelVariable
from utils.mltools import create_shap_explainer, ShapResults, XgbOptunaResult


# ==== Types ==== #
class InputData(TypedDict):
    targets: list[ModelTarget]
    variables: list[ModelVariable]


class OutputData(TypedDict):
    results: list[tuple[str, ShapResults]]


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/shap_results"
NUM_SAMPLE: Final[int] = -1  # Use all samples
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {
        "targets": models.MODEL_TARGETS,
        "variables": models.MODEL_VARIABLES,
    }


def process_data(in_data: InputData) -> OutputData:
    results: list[tuple[str, ShapResults]] = []
    for target in in_data["targets"]:
        for variable in in_data["variables"]:
            model_result: XgbOptunaResult = models.model_result(target, variable)
            shap_results: ShapResults = create_shap_explainer(
                model=model_result["best_model"],
                x_train=model_result["x_train"],
                x_test=model_result["x_test"],
                num_sample=NUM_SAMPLE,
            )
            results.append((f"{target}_{variable}", shap_results))

    return {
        "results": results,
    }


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for key, val in out_data["results"]:
        with open(os.path.join(OUTPUT_DIR, f"{key}.pickle"), "wb") as f:
            pickle.dump(val, f)


# =================== #


def main() -> None:
    in_data: InputData = load_data()
    out_data: OutputData = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
