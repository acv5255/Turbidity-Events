"""
Author: Andrew Vierbicher
Date: 2025-08-07
Purpose: The purpose of this script is to delineate the hydrologic
events present in each of the sites and then delineate the hydrologic events
"""

from multiprocessing import Pool
from typing import Final, Literal, TypedDict
import os
import pandas as pd
from pandas import DataFrame
from pandas import Series
from rich.traceback import install
import data.turb_discharge_components as comp_data
from utils.event_delineation import (
    QuantifiedEvents,
    quantify_event_metrics_v3,
    quantify_event_metrics,
)
import warnings

warnings.filterwarnings("ignore")

install(show_locals=True)


# ==== Types ==== #
class InputData(TypedDict):
    site_nos: list[str]


class OutputData(TypedDict):
    event_df: DataFrame
    hyst_df: DataFrame


# =============== #

# ==== Constants ==== #
QUANT_VERSION: Final[Literal["v1", "v2", "v3"]] = "v3"
OUTPUT_DIR: Final[str] = "data/hydrologic_events"
SITE_DIR: Final[str] = os.path.join(OUTPUT_DIR, "site_data")
EVENT_FILE: Final[str] = os.path.join(OUTPUT_DIR, "all_events_metrics.csv")
QUANTIFIED_EVENTS_FILE: Final[str] = os.path.join(OUTPUT_DIR, "quantified_events.csv")
RUNOFF_THRESHOLD: Final[float] = 0.25
RATIO_THRESHOLD: Final[float] = 0.25
PEAK_PROMINENCE: Final[float] = 0.5
DISCHARGE_THRESHOLD: Final[float] = 0.1
Q_PERCENTILE_THRESHOLD: Final[float] = 0.9
WINDOW_SIZE: Final[int] = 5
PEAK_DISTANCE_HOURS: Final[int] = 12
RUNOFF_DIFF_THRESHOLD: Final[float] = 0.001
NUM_THREADS: Final[int] = 24
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"site_nos": comp_data.turb_component_site_nos()}  # type: ignore


def process_site(site_no: str) -> tuple[DataFrame, DataFrame]:
    try:
        # Delineate the hydrologic events
        df: DataFrame = comp_data.get_turb_site_components(site_no)  # type: ignore

        res: QuantifiedEvents
        if QUANT_VERSION == "v1":
            res = quantify_event_metrics(
                site_no,
                df,
                ratio_threshold=RATIO_THRESHOLD,
                window_size=WINDOW_SIZE,
                runoff_threshold=RUNOFF_THRESHOLD,
            )
        elif QUANT_VERSION == "v3":
            res = quantify_event_metrics_v3(
                site_no,
                df,
                ratio_threshold=RATIO_THRESHOLD,
                window_size=WINDOW_SIZE,
                peak_distance_hours=PEAK_DISTANCE_HOURS,
                # runoff_threshold=RUNOFF_THRESHOLD,
                # discharge_threshold=DISCHARGE_THRESHOLD,
            )
        else:
            raise RuntimeError(f"Unknown version: {QUANT_VERSION}")

        event_df: DataFrame = res["labeled_df"]
        metric_df: DataFrame = res["metrics_df"]
        hyst_df: DataFrame = res["hysteresis_df"]

        os.makedirs(SITE_DIR, exist_ok=True)
        event_df.to_csv(os.path.join(SITE_DIR, f"{site_no}.csv"))

        print(f"Found {metric_df.shape[0]} events for {site_no}")

        return metric_df, hyst_df
    except Exception as e:
        print(f"Failed on site: {site_no} with error {e}")
        return DataFrame(), DataFrame()


def process_data(in_data: InputData) -> OutputData:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with Pool(NUM_THREADS) as pool:
        res_dfs: list[tuple[DataFrame, DataFrame]] = pool.map(
            process_site, in_data["site_nos"]
        )

    event_dfs: list[DataFrame] = [x[0] for x in res_dfs]
    hyst_dfs: list[DataFrame] = [x[1] for x in res_dfs]

    return {
        "event_df": pd.concat(event_dfs).reset_index(drop=True),
        "hyst_df": pd.concat(hyst_dfs),
    }


def save_data(out_data: OutputData) -> None:
    ev_df: DataFrame = out_data["event_df"]
    ev_df.to_csv(EVENT_FILE)

    val_counts: Series = ev_df.site_no.value_counts()
    print(f"Event value counts: \n{val_counts}")

    out_data["hyst_df"].to_csv(QUANTIFIED_EVENTS_FILE)


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
