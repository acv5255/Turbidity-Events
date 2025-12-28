"""
Author: Andrew Vierbicher
Date: 2025-08-22
Purpose: The purpose of this script is to do random forest regression on various turbidity metrics given a
small subset of features
"""

import pickle
from typing import Final, TypedDict
import os
from pandas import DataFrame
import data.catchment_attributes as attrs
from utils.mltools import (
    XgbOptunaResult,
    train_xgb_regressor,
    XgbParamRanges,
)


# ==== Types ==== #
class InputData(TypedDict):
    x_df: DataFrame
    y_df: DataFrame


class OutputData(TypedDict):
    mean_turb_res: XgbOptunaResult
    median_turb_res: XgbOptunaResult
    turb_std_res: XgbOptunaResult
    turb_iqr_res: XgbOptunaResult


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/turb_stat_modeling"
EXCLUDE_COLS: Final[list[str]] = [
    "TOT_WBM_PET",
    "TOT_WBM_AET",
    "TOT_OLSON_PERM",
    "TOT_TWI",
    "TOT_NDAMS2013",
    "TOT_NID_STORAGE2013",
    "TOT_NLCD19_12",
    "TOT_NLCD19_21",
    "TOT_NLCD19_22",
    "TOT_NLCD19_23",
    "TOT_NLCD19_24",
    "TOT_NLCD19_41",
    "TOT_NLCD19_42",
    "TOT_NLCD19_43",
    "TOT_NLCD19_81",
    "TOT_NLCD19_82",
    "TOT_NLCD19_95",
]
FOREST_CODES: Final[list[int]] = [41, 42, 43]
TEST_PROP: Final[float] = 0.25
NUM_TRIALS: Final[int] = 1_000
HYPER_PARAM_RANGES: XgbParamRanges = {
    "n_estimators": (500, 5_000),
    "max_depth": (3, 15),
    "subsample": (0.1, 1.0),
    "colsample_bytree": (0.1, 1.0),
    "lambda_val": (1.0, 1_000.0),
    "alpha_val": (1.0, 1_000.0),
}
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    raw_data = attrs.turb_stats_dataset()
    turb_df: DataFrame = raw_data["turb_stats"]
    attr_df: DataFrame = raw_data["attributes"]

    site_nos: set[str] = set(attr_df.index.tolist()).intersection(
        turb_df.index.tolist()
    )
    turb_df = turb_df.loc[turb_df.index.isin(site_nos)].sort_index()
    attr_df = attr_df.loc[attr_df.index.isin(site_nos)].sort_index()

    # Create new relevant columns
    attr_df["aridity_index"] = attr_df["TOT_WBM_PET"] / attr_df["TOT_PPT7100_ANN"]
    attr_df["evaporative_index"] = attr_df["TOT_WBM_AET"] / attr_df["TOT_PPT7100_ANN"]
    lu_df = attrs.land_use_components()  # Urban, agricultural, and undeveloped portions
    attr_df["percent_urban"] = lu_df["percent_urban"]
    attr_df["percent_agricultural"] = lu_df["percent_agricultural"]
    attr_df["percent_undeveloped"] = lu_df["percent_undeveloped"]
    attr_df["percent_forest"] = attrs.get_land_use_prop(attr_df, FOREST_CODES, "forest")

    # Exlude older irrelevant columns
    x_df: DataFrame = attr_df.drop(columns=EXCLUDE_COLS)
    print(f"Shape of problem: {x_df.shape}, {turb_df.shape}")

    return {"x_df": x_df.sort_index(), "y_df": turb_df.sort_index()}


def process_data(data: InputData) -> OutputData:
    res: OutputData = {
        "mean_turb_res": train_xgb_regressor(
            data["x_df"],
            data["y_df"]["mean_turbidity"],
            params=HYPER_PARAM_RANGES,
            test_prop=TEST_PROP,
            num_trials=NUM_TRIALS,
        ),
        "median_turb_res": train_xgb_regressor(
            data["x_df"],
            data["y_df"]["median_turbidity"],
            params=HYPER_PARAM_RANGES,
            test_prop=TEST_PROP,
            num_trials=NUM_TRIALS,
        ),
        "turb_std_res": train_xgb_regressor(
            data["x_df"],
            data["y_df"]["std"],
            params=HYPER_PARAM_RANGES,
            test_prop=TEST_PROP,
            num_trials=NUM_TRIALS,
        ),
        "turb_iqr_res": train_xgb_regressor(
            data["x_df"],
            data["y_df"]["iqr"],
            params=HYPER_PARAM_RANGES,
            test_prop=TEST_PROP,
            num_trials=NUM_TRIALS,
        ),
    }

    return res


def save_data(data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(os.path.join(OUTPUT_DIR, "mean_turb.pickle"), "wb") as f:
        pickle.dump(data["mean_turb_res"], f)

    with open(os.path.join(OUTPUT_DIR, "median_turb.pickle"), "wb") as f:
        pickle.dump(data["median_turb_res"], f)

    with open(os.path.join(OUTPUT_DIR, "turb_std.pickle"), "wb") as f:
        pickle.dump(data["turb_std_res"], f)

    with open(os.path.join(OUTPUT_DIR, "turb_iqr.pickle"), "wb") as f:
        pickle.dump(data["turb_iqr_res"], f)

    return


# =================== #


def main() -> None:
    data: InputData = load_data()
    processed_data: OutputData = process_data(data)
    save_data(processed_data)


if __name__ == "__main__":
    main()
