"""
Author: Andrew Vierbicher
Date: 2025-08-13
Purpose: The purpose of this script is to train
XGBoost regression models for the turbidity event metrics
and then calculate the SHAP values for these trained models
"""

import datetime
import os
from typing import Final, TypedDict
import pickle
import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from rich.traceback import install  # type: ignore
import data.hydrologic_events as events
import data.catchment_attributes as attrs
from utils.mltools import (
    XgbParamRanges,
    select_xgb_subset,
    SubsetShapResult,
)

install()  # type: ignore


# ==== Types ==== #
class InputData(TypedDict):
    x_df: DataFrame
    y_df: DataFrame
    meta_df: DataFrame
    catch_types: Series


class OutputData(TypedDict):
    all_turb_increase: SubsetShapResult
    urban_turb_increase: SubsetShapResult
    agricultural_turb_increase: SubsetShapResult
    mixed_turb_increase: SubsetShapResult
    undeveloped_turb_increase: SubsetShapResult


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/turb_events_models"
XGB_PARAMS: Final[XgbParamRanges] = {
    "eta": (0.01, 0.1),
    "gamma": (0.5, 25.0),
    "n_estimators": (25, 1_000),
    "max_depth": (3, 7),
    "min_child_weight": (1, 100),
    "subsample": (0.25, 1.0),
    "colsample_bytree": (0.25, 1.0),
    "lambda_val": (1.0, 100.0),
    "alpha_val": (1.0, 100.0),
}
Y_COLS: Final[list[str]] = [
    "turb_change",
    # "turb_increase",
    # "max_turb",
]
MODEL_ORDER: Final[list[str]] = [
    "undeveloped",
    "agricultural",
    "urban",
    "mixed",
]
META_COLUMNS: list[str] = [
    "start_date",
    "end_date",
    "discharge_threshold_value",
]
DROP_COLS: list[str] = [
    "max_ratio",
    "delineated_event_length_hours",
    "num_discharge_measurements",
    "num_turb_measurements",
    "num_ppt_measurements",
    "num_interp",
    "hysteresis_index",
    "max_turb",
    # "turb_change",
    "turb_increase",
    "min_turb",
    "turb_decrease",
]
MIN_RATIO: Final[float] = 3.0  # minimum runoff:baseflow ratio
NUM_JOBS: Final[int] = 24
TEST_SIZE: Final[float] = 0.2
NUM_SAMPLE: Final[int] = 1_000
NUM_FOLDS: Final[int] = 4
NUM_FEATURES: Final[dict[str, int]] = {
    "all": 15,
    "undeveloped": 15,
    "agricultural": 15,
    "urban": 15,
    "mixed": 15,
}
LOG_SCALE: Final[bool] = False
ABS_CHANGE: Final[bool] = False
ARCSINH_SCALE: Final[bool] = False
GAP_FACTOR: Final[float] = 0.5
GAP_POWER: Final[float] = 1.0
SUBSET: list[str] = ["agricultural"]
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    event_df = events.selected_event_metrics().set_index("site_no").sort_index()
    site_nos: list[str] = event_df.index.unique().tolist()
    catch_types: Series = attrs.catchment_types()
    catch_types = catch_types.loc[catch_types.index.isin(site_nos)]
    attr_df = attrs.relevant_attributes().sort_index()
    lu_df: DataFrame = attrs.land_use_components(include_forest=True)
    rip_lu_df: DataFrame = attrs.land_use_components(riparian=True, include_forest=True)
    land_use_df: DataFrame = lu_df.merge(
        rip_lu_df, left_index=True, right_index=True, how="inner"
    )

    comb_attr_df: DataFrame = attr_df.merge(
        land_use_df, left_index=True, right_index=True, how="inner"
    )

    comb_df: DataFrame = pd.merge(
        left=event_df,
        right=comb_attr_df,
        left_index=True,
        right_index=True,
        how="inner",
    )

    nlcd_cols: list[str] = [col for col in comb_df.columns if "NLCD" in col]
    comb_df.drop(columns=nlcd_cols, inplace=True)

    xy_df = comb_df.assign(
        day_of_year=comb_df.start_date.map(lambda x: x.day_of_year)
    ).drop(columns=META_COLUMNS)

    meta_df: DataFrame = comb_df[META_COLUMNS]

    xy_df.drop(columns=DROP_COLS, inplace=True)

    x_df: DataFrame = xy_df.drop(columns=Y_COLS)
    y_df: DataFrame = xy_df[Y_COLS]
    if LOG_SCALE:
        y_df = y_df.map(lambda x: np.log10(x + 0.1))

    if ABS_CHANGE:
        y_df = y_df.abs()

    print(f"Target columns: {y_df.columns.tolist()}")

    print(f"Y Description: {y_df.describe()}")

    print("Attribute columns:")
    for col in x_df.columns:
        print(col)

    print(f"Shape of X: {x_df.shape}")
    print(f"Shape of Y: {y_df.shape}")

    return {"x_df": x_df, "y_df": y_df, "meta_df": meta_df, "catch_types": catch_types}


def process_func(
    name: str, x_df: DataFrame, y_ser: Series
) -> tuple[str, str, SubsetShapResult]:
    res: SubsetShapResult = select_xgb_subset(
        x_df,
        y_ser,
        XGB_PARAMS,
        n_folds=NUM_FOLDS,
        test_prop=TEST_SIZE,
        n_jobs=NUM_JOBS,
        random_seed=1,
        num_trials=NUM_SAMPLE,
        print_values=False,
        num_subset=NUM_FEATURES[name],
        gap_factor=GAP_FACTOR,
        gap_power=GAP_POWER,
        verbose=True,
    )

    return name, y_ser.name, res  # type: ignore


def process_data(in_data: InputData) -> OutputData:
    x_df: DataFrame = in_data["x_df"]
    y_df: DataFrame = in_data["y_df"]
    if ARCSINH_SCALE:
        y_df = y_df.map(np.arcsinh)
    meta_df: DataFrame = in_data["meta_df"]
    catch_types: Series = in_data["catch_types"]

    out_data: OutputData = {}  # type: ignore

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    x_df.to_csv(os.path.join(OUTPUT_DIR, "x_df.csv"))
    y_df.to_csv(os.path.join(OUTPUT_DIR, "y_df.csv"))
    meta_df.to_csv(os.path.join(OUTPUT_DIR, "meta_df.csv"))

    args: list[tuple[str, DataFrame, Series]] = [
        ("all", x_df, y_df[col]) for col in Y_COLS
    ]

    print(f"Selecting subset: {SUBSET}")

    if len(args[0][1]) == 0:
        raise RuntimeError("Failed to find anything for `all`")

    for catch_type in reversed(MODEL_ORDER):
        sub_x_df: DataFrame = x_df.loc[
            x_df.index.isin(catch_types[catch_types == catch_type].index)
        ].copy()
        sub_y_df: DataFrame = y_df.loc[
            y_df.index.isin(catch_types[catch_types == catch_type].index)
        ].copy()
        args = [(catch_type, sub_x_df, sub_y_df[col]) for col in Y_COLS] + args

        catch_dir: str = os.path.join(OUTPUT_DIR, catch_type)
        os.makedirs(catch_dir, exist_ok=True)
        sub_x_df.to_csv(os.path.join(catch_dir, "x_df.csv"))
        sub_y_df.to_csv(os.path.join(catch_dir, "y_df.csv"))

    print(f"Number of models: {len(args)}")

    for arg in args:
        if len(SUBSET) > 0 and arg[0] not in SUBSET:
            continue

        print(arg[0])
        print(f"Shape of x: {arg[1].shape}")
        print(f"Shape of y: {arg[2].shape}")
        print()

        if len(arg[1]) == 0:
            raise RuntimeError(f"No data for {arg[0]}")

    results: list[tuple[str, str, SubsetShapResult]] = []

    # with Pool(5) as pool:
    #     results = pool.starmap(process_func, args)

    for arg in args:
        name, key, res = process_func(*arg)
        print(name)
        print(
            f"Base: Train={round(res['base_model']['r2_train'], 2)}, Test={round(res['base_model']['r2_test'], 2)}"
        )
        print(
            f"Base: Train={round(res['sub_model']['r2_train'], 2)}, Test={round(res['sub_model']['r2_test'], 2)}"
        )
        results.append((name, key, res))

    for name, key, val in results:
        out_data[f"{name}_{key}"] = val  # type: ignore

    return out_data


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Results:")

    key: str
    val: SubsetShapResult
    for key, val in out_data.items():  # type: ignore
        print(key)
        print(
            f"Full model: Train={round(val['base_model']['r2_train'], 2)}, Test={round(val['base_model']['r2_test'], 2)}"
        )
        print(
            f"Sub model: Train={round(val['sub_model']['r2_train'], 2)}, Test={round(val['sub_model']['r2_test'], 2)}"
        )
        print("")
        output_file = os.path.join(OUTPUT_DIR, f"{key}.pickle")
        output_file = output_file.replace("increase", "change")

        if os.path.exists(output_file):
            cur_date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            new_file = output_file + f".{cur_date}"
            os.rename(output_file, new_file)
            print(f"Renamed {output_file} to {new_file}")

        with open(output_file, "wb") as f:
            pickle.dump(val, f)


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
