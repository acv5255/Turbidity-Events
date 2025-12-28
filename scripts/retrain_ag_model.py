"""
Author: Andrew Vierbicher
Date: 2025-08-27
Purpose: The purpose of this script is to
"""

from typing import TypedDict, Final
import os
from pandas import DataFrame, Series
import data.hydrologic_events as events
from utils.mltools import XgbOptunaResult, select_xgb_subset, SubsetShapResult


# ==== Types ==== #
class InputData(TypedDict):
    x_df: DataFrame
    y_df: DataFrame


# =============== #

# ==== Constants ==== #
OUTPUT_DIR: Final[str] = "data/shap_results"
# =================== #
