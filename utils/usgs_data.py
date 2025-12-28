"""
This file contains useful functions for accessing USGS data
"""

import functools
import os
from typing import Final, Optional
from datetime import date
from multiprocessing import Pool
from dataretrieval import nwis  # type: ignore
from geopandas import GeoDataFrame  # type: ignore
from pandas import DataFrame, Series
import pandas as pd

# ==== Constants ==== #
DEFAULT_START_DATE: Final[date] = date(1900, 1, 1)
DEFAULT_END_DATE: Final[date] = date(2100, 1, 1)
CFS_TO_CMS: Final[float] = 0.0283168
TURB_CODE: Final[str] = "63680"
DISCHARGE_CODE: Final[str] = "00060"
STATE_CODES: Final[
    list[str]
] = [  # 2 letter state codes for each of the states of the United States
    "AK",
    "AL",
    "AR",
    "AZ",
    "CA",
    "CO",
    "CT",
    "DC",
    "DE",
    "FL",
    "GA",
    "HI",
    "IA",
    "ID",
    "IL",
    "IN",
    "KS",
    "KY",
    "LA",
    "MA",
    "MD",
    "ME",
    "MI",
    "MN",
    "MO",
    "MS",
    "MT",
    "NC",
    "ND",
    "NE",
    "NH",
    "NJ",
    "NM",
    "NV",
    "NY",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VA",
    "VT",
    "WA",
    "WI",
    "WV",
    "WY",
]
# =================== #


def get_state_sites(
    param_code: str,
    state_code: str,
    start_date: Optional[date],
    end_date: Optional[date],
    site_type: Optional[str] = None,
    service: Optional[str] = None,
) -> GeoDataFrame:
    if start_date is None:
        start_date = DEFAULT_START_DATE
    if end_date is None:
        end_date = DEFAULT_END_DATE

    start_date_str: str = start_date.strftime("%Y-%m-%d")  # type: ignore
    end_date_str: str = end_date.strftime("%Y-%m-%d")  # type: ignore

    try:
        sites: GeoDataFrame
        sites, _ = nwis.get_info(  # type: ignore
            stateCd=state_code,
            parameterCd=param_code,
            startDt=start_date_str,
            endDt=end_date_str,
            siteType=site_type,
            hasDataTypeCd=service,
        )
    except Exception:
        print(f"Failed on state: {state_code} for parameter {param_code}")
        sites = GeoDataFrame()

    return sites


def get_sites(
    param_code: str | int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    site_type: str = "ST",
    service: Optional[str] = None,
    num_threads: int = -1,
) -> GeoDataFrame:
    if num_threads < 1:
        num_threads = os.cpu_count()  # type: ignore

    if start_date is None:
        start_date = DEFAULT_START_DATE
    if end_date is None:
        end_date = DEFAULT_END_DATE

    partial_callable = functools.partial(
        get_state_sites,
        str(param_code).zfill(5),  # type: ignore
        start_date=start_date,
        end_date=end_date,
        site_type=site_type,
        service=service,
    )

    with Pool(num_threads) as p:
        sites: list[DataFrame] = p.map(partial_callable, STATE_CODES)

    return GeoDataFrame(pd.concat(sites).reset_index(drop=True), geometry="geometry")


def get_param_cols(df: DataFrame, param_code: str) -> list[str]:
    """
    Select the columns from a dataframe that contain data
    """
    return [col for col in df.columns if param_code in col and "_cd" not in col]


def get_turb_cols(df: DataFrame) -> list[str]:
    """
    Select the columns from a dataframe that contain turbidity data
    """
    return get_param_cols(df, TURB_CODE)


def get_discharge_cols(df: DataFrame) -> list[str]:
    """
    Select the columns from a dataframe that contain discharge data
    """
    return get_param_cols(df, DISCHARGE_CODE)


def merge_site_turb_discharge(df: DataFrame) -> DataFrame:
    """
    Take a raw dataframe returned frrom the USGS service and compress it into a
    dataframe with fewer columns - only one for discharge and one for turbidity.
    Do this by averaging the turbidity and discharge data into single columns.
    Additionally, convert the discharge from cubic feet per second to cubic meters per second
    """
    turb_cols: list[str] = get_turb_cols(df)
    discharge_cols: list[str] = get_discharge_cols(df)

    turb_mean: Series = df[turb_cols].mean(axis=1)
    discharge_mean: Series = df[discharge_cols].mean(axis=1)
    discharge_mean = discharge_mean * CFS_TO_CMS

    turb_mean.name = "turbidity_fnu"
    discharge_mean.name = "discharge_cms"

    return pd.concat([turb_mean, discharge_mean], axis=1)
