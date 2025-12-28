"""
Author: Andrew Vierbicher
Date: 2025-08-12
Purpose: The purpose of this script is to select the relevant attributes from the NHDPlus dataset
and store them in an easily accessible DataFrame
"""

from typing import Final, TypedDict
import os
from pandas import DataFrame
import data.catchment_attributes as attrs


# ==== Types ==== #
class InputData(TypedDict):
    attr_df: DataFrame
    attr_names: list[str]


class OutputData(TypedDict):
    relevant_attrs: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/catchment_attributes"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "relevant_attributes.csv")
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {
        "attr_df": attrs.catchment_attributes(),
        "attr_names": attrs.relevant_attribute_names(),
    }


def process_data(in_data: InputData) -> OutputData:
    relevant_attrs: DataFrame = in_data["attr_df"][in_data["attr_names"]]
    return {"relevant_attrs": relevant_attrs}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["relevant_attrs"].to_csv(OUTPUT_FILE)


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
