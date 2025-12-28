"""
Author: Andrew Vierbicher
Date: 2025-08-11
Purpose: The purpose of this script is to unzip all of the compressed hourly precipitation data
"""

from typing import Final, TypedDict
import os
from glob import glob
import subprocess


# ==== Types ==== #
class InputData(TypedDict):
    compressed_paths: list[str]


class OutputData(TypedDict):
    pass


# =============== #

# ==== Constants ==== #
DATA_DIR: Final[str] = "data/hourly_precipitation_data/zipped_data"
# =================== #


# ==== Functions ==== #
def load_data() -> InputData:
    file_paths: list[str] = sorted(glob(os.path.join(DATA_DIR, "*.tar")))
    print(f"Final path: {file_paths[-1]}")
    return {"compressed_paths": file_paths}


def process_data(in_data: InputData) -> OutputData:
    for tar_path in in_data["compressed_paths"]:
        # Get the year and the file name
        file_name = os.path.basename(tar_path)
        year: int = int(file_name.split(".")[0].split("_")[1][0:4])

        # Unzip the tar file
        unzipped_dir: str = tar_path.replace(".tar", "")
        if not os.path.exists(unzipped_dir):
            os.mkdir(unzipped_dir)
            command: str = f"tar -xf {tar_path} -C {unzipped_dir}"
            subprocess.run(command, shell=True)

        if year < 2019:
            # Find the larger file
            stage_files: list[str] = glob(
                os.path.join(unzipped_dir, "**", "stage4.*"), recursive=True
            )

            try:
                assert len(stage_files) == 1
            except AssertionError:
                print(f"Failed on directory: {unzipped_dir}")
                continue
            stage_file = stage_files[0]

            daily_dir = os.path.join(os.path.dirname(stage_file), "stage4")
            if not os.path.exists(daily_dir):
                os.mkdir(daily_dir)
                next_command = f"tar -xf {stage_file} -C {daily_dir}"
                subprocess.run(next_command, shell=True)

            # Now unzip each of the daily names
            daily_tar_files: list[str] = glob(os.path.join(daily_dir, "ST4.*"))
            for daily_name in daily_tar_files:
                file_name = os.path.basename(daily_name)
                meas_date = file_name.split(".")[-1]
                daily_unzipped_dir = os.path.join(
                    os.path.dirname(daily_name), meas_date
                )
                if not os.path.exists(daily_unzipped_dir):
                    os.mkdir(daily_unzipped_dir)
                    command = f"tar -xf {daily_name} -C {daily_unzipped_dir}"
                    subprocess.run(command, shell=True)

                z_files: list[str] = glob(os.path.join(daily_unzipped_dir, "*.01h.Z"))
                for z_file in z_files:
                    new_file = z_file.replace(".Z", "")
                    if not os.path.exists(new_file):
                        subprocess.run(f"uncompress {z_file}", shell=True)
        else:
            # Need to process this a different way
            days_files: list[str] = glob(
                os.path.join(
                    unzipped_dir,
                    "**",
                    "ST4.*.01h.gz",
                ),
                recursive=True,
            )
            for day_file in days_files:
                subprocess.run(f"gzip -d {day_file}", shell=True)

    # Now, check over each of the files to see if they are unzipped
    z_files = glob(os.path.join(DATA_DIR, "**", "*.01h.Z"), recursive=True)
    for z_file in z_files:
        if not os.path.exists(z_file.replace(".Z", "")):
            subprocess.run(f"uncompress {z_file}", shell=True)

    gz_files: list[str] = glob(os.path.join(DATA_DIR, "**", "*.01h.gz"), recursive=True)
    for gz_file in gz_files:
        unzipped_file = gz_file.replace(".gz", "")
        if not os.path.exists(unzipped_file):
            subprocess.run(f"gzip -d {gz_file}", shell=True)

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
