"""
Author: Andrew Vierbicher
Date: 2025-11-06
Purpose: The purpose of this script is to train an ensemble
of deep neural networks used for predicting turbidity events
"""

from datetime import datetime
import os
from typing import Final, TypedDict
from pandas import DataFrame

import data.turb_events_models as models
import data.deep_learning as dl
import utils.deep_learning as udl


# ==== Types ==== #
class InputData(TypedDict):
    data_discharge_input: (
        dl.TurbidityData
    )  # Input data with the model predicting turbidity only
    data_discharge_input_log: (
        dl.TurbidityData
    )  # Input data with the model predicting turbidity only (log-scale)
    data_predict_discharge: (
        dl.TurbidityData
    )  # Input data with the model predicting discharge as well
    data_predict_discharge_log: (
        dl.TurbidityData
    )  # Input data with the model predicting discharge as well (log-scale)
    c_cols: list[str]


class OutputData(TypedDict):
    res_df: DataFrame  # Result of all model simulations


# =============== #

# ==== Constants ==== #
START_TIME: Final[datetime] = datetime.now()
OUTPUT_DIR: Final[str] = "data/deep_learning/"
RESULTS_FILE: Final[str] = os.path.join(
    OUTPUT_DIR, f"training_results_{START_TIME.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
)
OBJ_FUNC_DIR: Final[str] = os.path.join(OUTPUT_DIR, "objective_functions")
MODEL_DIR: Final[str] = os.path.join(OUTPUT_DIR, "trained_models")
DROPOUTS: list[float] = [0.25]
HIDDEN_SIZES: list[int] = [64]
KERNEL_SIZES: list[int] = [15]
CNN_OUT_CHANNELS: list[int] = [16]
CONSTANT_CNN_OUT_CHANNELS: Final[int] = 16
CONSTANT_KERNEL_SIZE: Final[int] = 11
X_COLS_DISCHARGE_INPUT: list[str] = [
    "ppt_kg_m2",
    "discharge",
    "tdmean",
    "tmean",
    "vpdmin",
    "vpdmax",
    "evi",
]
X_COLS_PREDICT_DISCHARGE: list[str] = [
    "ppt_kg_m2",
    "tdmean",
    "tmean",
    "vpdmin",
    "vpdmax",
    "evi",
]
Y_COLS_DISCHARGE_INPUT: list[str] = ["turbidity_fnu"]
Y_COLS_PREDICT_DISCHARGE: list[str] = ["discharge", "turbidity_fnu"]
RANDOM_SEED: Final[int] = 0
LEARNING_RATE: Final[float] = 1e-3
NUM_EPOCHS: Final[int] = 500
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    mod = models.model_result("all", "turb_change")
    c_cols: list[str] = mod["sub_shap_values"]["shap_values"].feature_names
    event_col_names: list[str] = ["max_ppt", "max_discharge", "discharge_increase"]
    c_cols = [c for c in c_cols if c not in event_col_names]

    os.makedirs(OBJ_FUNC_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    in_data: InputData = {
        "data_predict_discharge": dl.load_turbidity_dataset(
            x_cols=X_COLS_PREDICT_DISCHARGE,
            y_cols=Y_COLS_PREDICT_DISCHARGE,
            c_cols=c_cols,
            log_scale=False,
        ),
        "data_discharge_input": dl.load_turbidity_dataset(
            x_cols=X_COLS_DISCHARGE_INPUT,
            y_cols=Y_COLS_DISCHARGE_INPUT,
            c_cols=c_cols,
            log_scale=False,
        ),
        "data_predict_discharge_log": dl.load_turbidity_dataset(
            x_cols=X_COLS_PREDICT_DISCHARGE,
            y_cols=Y_COLS_PREDICT_DISCHARGE,
            c_cols=c_cols,
            log_scale=True,
        ),
        "data_discharge_input_log": dl.load_turbidity_dataset(
            x_cols=X_COLS_DISCHARGE_INPUT,
            y_cols=Y_COLS_DISCHARGE_INPUT,
            c_cols=c_cols,
            log_scale=True,
        ),
        "c_cols": c_cols,
    }

    return in_data


def process_func(args: dict) -> list[dl.TrainingEpoch]:
    return dl.train_model(**args)


def process_data(in_data: InputData) -> OutputData:
    c_cols: list[str] = in_data["c_cols"]
    data_rows: list[dl.TrainingEpoch] = []
    for dropout in DROPOUTS:
        for hidden_size in HIDDEN_SIZES:
            model_params_discharge_input: dict[str, float | int] = {
                "input_size": len(X_COLS_DISCHARGE_INPUT) + len(c_cols),
                "output_size": len(Y_COLS_DISCHARGE_INPUT),
                "dropout": dropout,
                "hidden_size": hidden_size,
                "num_layers": 1,
                "kernel_size": CONSTANT_KERNEL_SIZE,
                "cnn_out_channels": CONSTANT_CNN_OUT_CHANNELS,
            }
            model_params_predict_discharge: dict[str, float | int] = {
                "input_size": len(X_COLS_PREDICT_DISCHARGE) + len(c_cols),
                "output_size": len(Y_COLS_PREDICT_DISCHARGE),
                "dropout": dropout,
                "hidden_size": hidden_size,
                "num_layers": 1,
                "kernel_size": CONSTANT_KERNEL_SIZE,
                "cnn_out_channels": CONSTANT_CNN_OUT_CHANNELS,
            }
            # ==== Train LSTMs ==== #
            # Linear scale, discharge as input
            data_rows += dl.train_model(
                model_type="cnn_lstm",
                data=in_data["data_discharge_input"],
                model_params=model_params_discharge_input,
                loss_func=udl.rmse_combined,
                learning_rate=LEARNING_RATE,
                x_cols=X_COLS_DISCHARGE_INPUT,
                y_cols=Y_COLS_DISCHARGE_INPUT,
                c_cols=c_cols,
                log_scale=False,
                random_state=RANDOM_SEED,
                model_output_dir=MODEL_DIR,
                num_epochs=NUM_EPOCHS,
                obj_func_output_dir=OBJ_FUNC_DIR,
            )

            # Linear scale, discharge as output
            data_rows += dl.train_model(
                model_type="cnn_lstm",
                data=in_data["data_predict_discharge"],
                model_params=model_params_predict_discharge,
                loss_func=udl.rmse_combined,
                learning_rate=LEARNING_RATE,
                x_cols=X_COLS_DISCHARGE_INPUT,
                y_cols=Y_COLS_DISCHARGE_INPUT,
                c_cols=c_cols,
                log_scale=False,
                random_state=RANDOM_SEED,
                model_output_dir=MODEL_DIR,
                num_epochs=NUM_EPOCHS,
                obj_func_output_dir=OBJ_FUNC_DIR,
            )

            # Log scale, discharge as input
            data_rows += dl.train_model(
                model_type="cnn_lstm",
                data=in_data["data_discharge_input_log"],
                model_params=model_params_discharge_input,
                loss_func=udl.rmse_combined,
                learning_rate=LEARNING_RATE,
                x_cols=X_COLS_DISCHARGE_INPUT,
                y_cols=Y_COLS_DISCHARGE_INPUT,
                c_cols=c_cols,
                log_scale=True,
                random_state=RANDOM_SEED,
                model_output_dir=MODEL_DIR,
                num_epochs=NUM_EPOCHS,
                obj_func_output_dir=OBJ_FUNC_DIR,
            )

            # Linear scale, discharge as output
            data_rows += dl.train_model(
                model_type="cnn_lstm",
                data=in_data["data_predict_discharge_log"],
                model_params=model_params_predict_discharge,
                loss_func=udl.rmse_combined,
                learning_rate=LEARNING_RATE,
                x_cols=X_COLS_PREDICT_DISCHARGE,
                y_cols=Y_COLS_PREDICT_DISCHARGE,
                c_cols=c_cols,
                log_scale=True,
                random_state=RANDOM_SEED,
                model_output_dir=MODEL_DIR,
                num_epochs=NUM_EPOCHS,
                obj_func_output_dir=OBJ_FUNC_DIR,
            )

            # ===================== #

            print(
                f"Finished training models with dropout={dropout}, hidden_size={hidden_size}"
            )

    return {"res_df": DataFrame(data_rows)}


def save_data(out_data: OutputData) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_data["res_df"].to_csv(RESULTS_FILE)


# =================== #


def main() -> None:
    in_data: InputData = load_data()
    out_data: OutputData = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
