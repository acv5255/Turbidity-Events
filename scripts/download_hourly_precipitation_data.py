"""
Python script to download selected files from rda.ucar.edu.
After you save the file, don't forget to make it executable
i.e. - "chmod 755 <name_of_script>"
"""

import os
from typing import Final
from urllib.request import OpenerDirector, build_opener
from multiprocessing import Pool
from urllib.error import URLError

opener: OpenerDirector = build_opener()

CHECKPOINT_FILE: Final[str] = "data/hourly_precipitation_data/checkpoint.txt"
OUTPUT_DIR: Final[str] = "data/hourly_precipitation_data/zipped_data"
BASE_NAME: Final[str] = (
    r"https://data-osdf.rda.ucar.edu/ncar/rda/d507005/NCEP/katz_{}{}.tar"
)

years: list[int] = [i for i in range(2005, 2025)]
months: list[int] = [i for i in range(1, 13)]

filelist: list[str] = [
    BASE_NAME.format(year, str(month).zfill(2)) for year in years for month in months
]

for month in range(1, 7):
    filelist.append(BASE_NAME.format(2025, str(month).zfill(2)))


def download_file(url: str) -> None:
    """Downloads a file from a URL and saves it to the OUTPUT_DIR.

    Args:
        url: The URL of the file to download.
    """
    ofile = os.path.basename(url)
    output_path = os.path.join(OUTPUT_DIR, ofile)

    if os.path.exists(output_path):
        print(f"Skipping {ofile}, already exists.")
        return

    print(f"Downloading {ofile} ...")
    try:
        infile = opener.open(url)
        with open(output_path, "wb") as outfile:
            outfile.write(infile.read())
        print(f"Finished downloading {ofile}.")
    except URLError as e:
        print(f"Failed to download {ofile}: {e}")


def main() -> None:
    """Downloads all files in the filelist in parallel."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with Pool() as pool:
        pool.map(download_file, filelist)

    with open(CHECKPOINT_FILE, "w+") as f:
        f.write("\n".join(filelist))
        f.write("\n")


if __name__ == "__main__":
    main()
