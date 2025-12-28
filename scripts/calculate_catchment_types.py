"""
Author: Andrew Vierbicher
Date: 2025-08-18
Purpose: The purpose of this script is to calculate the catchment types for each of the
catchments included in this study
"""

from typing import Final, TypedDict
import os
from pandas import DataFrame, Series
import data.catchment_attributes as attrs


# ==== Types ==== #
class InputData(TypedDict):
    attr_df: DataFrame


class OutputData(TypedDict):
    catch_types: Series


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/catchment_attributes"
OUTPUT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "catchment_types.csv")
URBAN_NLCD_CODES: list[int] = [21, 22, 23, 24]
FOREST_NLCD_CODES: list[int] = [41, 42, 43]
AG_NLCD_CODES: list[int] = [81, 82]
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"attr_df": attrs.catchment_attributes()}


def get_land_use_prop(attr_df: DataFrame, codes: list[int], name: str) -> Series:
    cols: list[str] = [f"TOT_NLCD19_{code}" for code in codes]
    ser: Series = attr_df[cols].sum(axis=1)
    ser.name = f"percent_{name}"

    return ser


def get_catchment_type(attr_ser: Series) -> str:
    if attr_ser.percent_agricultural >= 50 and attr_ser.percent_urban <= 5:
        return "agricultural"
    elif attr_ser.percent_agricultural <= 25 and attr_ser.percent_urban <= 5:
        return "undeveloped"
    elif attr_ser.percent_agricultural <= 25 and attr_ser.percent_urban >= 25:
        return "urban"
    else:
        return "mixed"


def process_data(in_data: InputData) -> OutputData:
    attr_df: DataFrame = in_data["attr_df"]

    urban_prop: Series = get_land_use_prop(attr_df, URBAN_NLCD_CODES, "urban")
    ag_prop: Series = get_land_use_prop(attr_df, AG_NLCD_CODES, "agricultural")

    attr_df[urban_prop.name] = urban_prop
    attr_df[ag_prop.name] = ag_prop

    land_uses: list[str] = []

    for _, ser in attr_df.iterrows():
        land_uses.append(get_catchment_type(ser))

    catch_types: Series = Series(land_uses, index=attr_df.index, name="catchment_type")

    print(f"Distribution of catchment types: \n{catch_types.value_counts()}")

    return {"catch_types": catch_types}


def save_data(out_data: OutputData) -> None:
    out_data["catch_types"].to_csv(OUTPUT_FILE)


# =================== #


def main() -> None:
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
