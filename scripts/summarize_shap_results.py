"""
Author: Andrew Vierbicher
Date: 2025-09-02
Purpose: The purpose of this script is to summarize the SHAP values of the results to produce
tables summarizing how each of the land use components influence the turbidity response
"""

from typing import Final, TypedDict
import os
from numpy.typing import NDArray
from pandas import DataFrame
from shap import Explanation  # type: ignore
import data.catchment_attributes as attrs
from data.catchment_attributes import AttributeType
import data.turb_events_models as models
from data.turb_events_models import ModelTarget
from utils.mltools import ShapResults


# ==== Types ==== #
class InputData(TypedDict):
    catch_types: list[ModelTarget]


class OutputData(TypedDict):
    shap_summary: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/turb_events_models"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "shap_summary.csv")
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"catch_types": ["all", "urban", "agricultural", "undeveloped", "mixed"]}


def process_data(in_data: InputData) -> OutputData:
    attr_map: dict[str, AttributeType] = attrs.attribute_classes_map()

    results: list[dict] = []

    catch_type: ModelTarget
    for catch_type in in_data["catch_types"]:
        mod_res: models.SubsetShapResult = models.model_result(
            catch_type, "turb_change"
        )
        shap_res: ShapResults = mod_res["sub_shap_values"]
        shap_vals: Explanation = shap_res["shap_values"]

        feature_names: list[str] = shap_vals.feature_names
        attribute_classes: list[AttributeType] = [
            attr_map[col] for col in feature_names
        ]

        avg_shap_vals: NDArray = abs(shap_vals.values).mean(axis=0)  # type: ignore

        for feature_name, attribute_class, shap_val in zip(
            feature_names, attribute_classes, avg_shap_vals
        ):
            results.append(
                {
                    "target_class": catch_type,
                    "attribute_class": attribute_class,
                    "feature_name": feature_name,
                    "shap_value": shap_val,
                }
            )

    summary_df = DataFrame(results)
    return {"shap_summary": summary_df}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["shap_summary"].to_csv(OUTPUT_FILE)


# =================== #


def main() -> None:
    data = load_data()
    out_data = process_data(data)
    save_data(out_data)


if __name__ == "__main__":
    main()
