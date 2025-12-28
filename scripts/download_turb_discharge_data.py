"""
Author: Andrew Vierbicher
Date: 2025-08-06
Purpose: The purpose of this script is to get all of the sites reporting both turbidity and discharge data
"""

import os
from typing import Final, TypedDict
from datetime import date
from multiprocessing import Pool
from geopandas import GeoDataFrame  # type: ignore
from dataretrieval import nwis  # type: ignore
import utils

# ==== Constants ==== #
START_DATE: Final[date] = date(year=2005, month=1, day=1)
END_DATE: Final[date] = date.today()
TURB_CODE: Final[str] = "63680"
DISCHARGE_CODE: Final[str] = "00060"
# =================== #


# ==== Types ==== #
class InputData(TypedDict):
    start_date: date
    end_date: date
    turb_code: str
    discharge_code: str


class OutputData(TypedDict):
    sites: GeoDataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/raw_turb_discharge_data"
SITE_DATA_DIR: Final[str] = "raw_site_data"
SITE_FILE: Final[str] = "sites.gpkg"
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    return {
        "start_date": START_DATE,
        "end_date": END_DATE,
        "turb_code": TURB_CODE,
        "discharge_code": DISCHARGE_CODE,
    }


def download_site(
    site_no: str,
    start_date: str,
    end_date: str,
    param_codes: list[str],
    output_dir: str,
) -> None:
    try:
        df, _ = nwis.get_iv(
            sites=site_no,
            start=start_date,
            end=end_date,
            parameterCd=param_codes,
            siteType="ST",
        )
        df.to_csv(os.path.join(output_dir, f"{site_no}.csv"))
    except Exception:
        print(f"Failed on site: {site_no}")

    return


def process_data(in_data: InputData) -> OutputData:
    turb_sites: GeoDataFrame = utils.get_sites(
        param_code=in_data["turb_code"],
        start_date=in_data["start_date"],
        end_date=in_data["end_date"],
        site_type="ST",
        service="iv",
    )

    q_sites: GeoDataFrame = utils.get_sites(
        param_code=in_data["discharge_code"],
        start_date=in_data["start_date"],
        end_date=in_data["end_date"],
        site_type="ST",
        service="iv",
    )

    site_nos: list[str] = list(
        set(turb_sites["site_no"].tolist()).intersection(q_sites["site_no"].tolist())
    )

    print(f"Found {len(site_nos)} potential sites")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    site_dir = os.path.join(OUTPUT_DIR, SITE_DATA_DIR)
    os.makedirs(site_dir, exist_ok=True)
    start_str = in_data["start_date"].strftime("%Y-%m-%d")
    end_str = in_data["end_date"].strftime("%Y-%m-%d")

    args: list[tuple[str, str, str, list[str], str]] = [
        (
            site_no,
            start_str,
            end_str,
            [in_data["turb_code"], in_data["discharge_code"]],
            site_dir,
        )
        for site_no in site_nos
    ]

    with Pool() as p:
        p.starmap(download_site, args)

    return {"sites": turb_sites.loc[turb_sites.site_no.isin(site_nos)]}


def save_data(out_data: OutputData) -> None:
    out_data["sites"].to_file(
        os.path.join(OUTPUT_DIR, SITE_FILE),
    )


# =================== #


def main() -> None:
    in_data = load_data()
    out_data = process_data(in_data)
    save_data(out_data)


if __name__ == "__main__":
    main()
