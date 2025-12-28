"""
Author: Andrew Vierbicher
Date: 2025-08-15
Purpose: The purpose of this script is to select sites with acceptable hydrologic
events. Some sites have far too many events, meaning that the sites have irregular discharge
and should not be included
"""

from typing import TypedDict, Final
import os
from geopandas import GeoDataFrame  # type: ignore
from pandas import DataFrame, Series
from rich.traceback import install
import data.raw_turb_discharge_data as raw_data
import data.hydrologic_events as events

install()


# ==== Types ==== #
class InputData(TypedDict):
    event_df: DataFrame
    site_gdf: GeoDataFrame


class OutputData(TypedDict):
    events: DataFrame
    sub_sites_gdf: GeoDataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/hydrologic_events"
Q_PCTL_THRESHOLD: Final[int] = 75
EVENTS_FILE: Final[str] = os.path.join(OUTPUT_DIR, "selected_event_metrics.csv")
SUB_SITES_FILE: Final[str] = os.path.join(OUTPUT_DIR, "selected_sub_sites.gpkg")
AVG_EVENTS_PER_YEAR_THRESHOLD: Final[int] = 50
MIN_RUNOFF_RATIO: Final[float] = 3.0
MIN_EVENT_PPT: Final[float] = 1.0  # Minimum precipitation for the event
EXCLUDE_SITES: Final[list[str]] = [
    "01104430",
    "12201950",
    "12148000",
    "14181500",
    "14187200",
    "14151000",
    "09327000",
    "07191288",
    "06893890",
    "06893830",
    "02344630",
    "02344673",
    "02344655",
]
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {
        "event_df": events.all_event_metrics(),
        "site_gdf": raw_data.raw_turb_discharge_sites(),
    }


def process_data(in_data: InputData) -> OutputData:
    event_df: DataFrame = in_data["event_df"]
    site_gdf: GeoDataFrame = in_data["site_gdf"]

    # Filter out events that are too small and have no data
    event_df = event_df.loc[
        (event_df.max_ratio >= MIN_RUNOFF_RATIO)
        & (event_df.num_interp == 0)
        & (event_df.discharge_increase > 0.1)
        & (event_df.tot_ppt > 1)
    ].dropna(subset=["turb_increase", "discharge_increase", "max_ppt"])

    event_df = event_df.loc[~event_df.site_no.isin(EXCLUDE_SITES)]

    # Filter out streams only
    stream_site_nos: list[str] = site_gdf.loc[
        site_gdf.site_tp_cd == "ST"
    ].site_no.tolist()
    event_df = event_df.loc[event_df.site_no.isin(stream_site_nos)]

    # Filter out sites with too many events
    site_no_groups = event_df.groupby(by="site_no")
    event_counts: Series = site_no_groups.size()  # type: ignore
    print(f"Event counts: {event_counts.head()}")  # type: ignore
    min_years: Series = site_no_groups.start_date.min().map(lambda x: x.year)
    print(f"Min years: {min_years.head()}")
    max_years: Series = site_no_groups.start_date.max().map(lambda x: x.year)
    print(f"Max years: {max_years.head()}")

    events_per_year: Series = event_counts / (max_years - min_years + 1)  # type: ignore

    # good_sites = events_per_year[
    #     events_per_year < AVG_EVENTS_PER_YEAR_THRESHOLD
    # ].index.tolist()
    good_sites = events_per_year.index.to_list()
    event_df = event_df.loc[event_df.site_no.isin(good_sites)]

    sub_sites_gdf: GeoDataFrame = site_gdf.loc[site_gdf.site_no.isin(good_sites)]
    sub_event_df: DataFrame = event_df.loc[event_df.site_no.isin(good_sites)]

    event_counts: dict[str, int] = sub_event_df.site_no.value_counts().to_dict()  # type: ignore

    good_site_nos: list[str] = sorted(
        [site_no for (site_no, num_events) in event_counts.items() if num_events > 2]  # type: ignore
    )

    sub_event_df = sub_event_df.loc[sub_event_df.site_no.isin(good_site_nos)]
    sub_sites_gdf = sub_sites_gdf.loc[sub_sites_gdf.site_no.isin(good_site_nos)]

    val_counts: Series = sub_event_df.site_no.value_counts()

    print(f"Minimum events: {val_counts.min()}")
    print(f"Maximum events: {val_counts.max()}")
    print(f"Median events: {val_counts.median()}")

    return {
        "events": sub_event_df,
        "sub_sites_gdf": sub_sites_gdf,
    }


def save_data(out_data: OutputData) -> None:
    print(f"Selected events from {out_data['events'].site_no.nunique()} sites")
    out_data["events"].to_csv(EVENTS_FILE)
    out_data["sub_sites_gdf"].to_file(SUB_SITES_FILE)


# =================== #


def main():
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
