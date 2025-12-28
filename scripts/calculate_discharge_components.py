from multiprocessing import Pool
import os
from typing import Final, TypedDict
from pandas import DataFrame, Series
from rich.traceback import install
import data.hourly_turb_discharge as hourly_data
import utils.baseflow_separation as bfs

install(show_locals=True)


# ==== Types ==== #
class InputData(TypedDict):
    data: DataFrame


class OutputData(TypedDict):
    pass


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/turb_discharge_components"
SITE_DIR: Final[str] = os.path.join(OUTPUT_DIR, "site_data")
NUM_FILTER_PASSES: Final[int] = 9  # Number of times to pass the filter over the data
BETA: Final[float] = 0.925  # The recursive digital filter function
INTERPOLATE: Final[bool] = True
INTERP_METHOD: Final[str] = "linear"
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {"data": hourly_data.load_full_time_series()}


def process_site(site_no: str, df: DataFrame) -> None:
    q: Series = df["discharge_mmd"]

    comp_df: DataFrame = bfs.separate_baseflow(
        q,
        n_passes=NUM_FILTER_PASSES,
        beta=BETA,
        interpolate=INTERPOLATE,
        interp_method=INTERP_METHOD,
    )

    comp_df["turbidity_fnu"] = df["turbidity_fnu"]
    comp_df["ppt_kg_m2"] = df["ppt_kg_m2"]

    os.makedirs(SITE_DIR, exist_ok=True)
    comp_df.to_csv(os.path.join(SITE_DIR, f"{str(site_no).zfill(8)}.csv"))

    return


def process_data(in_data: InputData) -> OutputData:
    args: list[tuple[str, DataFrame]] = [
        (site_no, sub_df)  # type: ignore
        for site_no, sub_df in in_data["data"].groupby("site_no")  # type: ignore
    ]

    with Pool() as pool:
        pool.starmap(process_site, args)

    return {}


def save_data(out_data: OutputData) -> None:
    return None


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
