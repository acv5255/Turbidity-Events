"""
This figure contains methods for quantifying hysteresis values
"""

from typing import TypedDict
import numpy as np
from pandas import Series, Timestamp
import warnings


# ==== Types ==== #
class HysteresisResults(TypedDict):
    site_no: str
    start_date: Timestamp
    end_date: Timestamp
    hysteresis_index: float


# =============== #


# ==== Functions ==== #
def calculate_hysteresis_index(q: Series, turb: Series) -> float:
    """
    Calculate the hysteresis index for a given turbidity and discharge series. Assume that `q` and `turb` have a
    datetime index and have identical indices. Note, this function also observes
    the data and removes any
    """
    try:
        q = (q - q.min()) / (q.max() - q.min())
        turb = (turb - turb.min()) / (turb.max() - turb.min())
        new_index = [i for i in range(len(q))]
        q.index = new_index  # type: ignore
        turb.index = new_index  # type: ignore

        peak_idx = q.idxmax()
        rising_q = q.iloc[:peak_idx]  # type: ignore
        falling_q = q.iloc[peak_idx:]  # type: ignore
        rising_turb = turb.iloc[:peak_idx]  # type: ignore
        falling_turb = turb.iloc[peak_idx:]  # type: ignore

        increments = np.arange(0.05, 1.0, 0.05)
        interp_rising = np.interp(
            increments, rising_q.to_numpy(), rising_turb.to_numpy()
        )
        interp_falling = np.interp(
            increments, falling_q.to_numpy(), falling_turb.to_numpy()
        )

        hi_values = interp_rising - interp_falling

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            hi_new = np.nanmean(hi_values.mean())

        return hi_new
    except Exception:
        return float("nan")


# =================== #
