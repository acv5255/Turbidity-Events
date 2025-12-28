"""
This module contains functions for separating a hydrologic signal into baseflow and runoff empirically
based on the recursive digital filter method devised by Lyne and Hollick (1979)
"""

from typing import Final
import pandas as pd
from pandas import DataFrame, Series
import numpy as np


# ==== Constants ==== #
BETA: Final[float] = 0.98
# =================== #


def runoff_filter(
    runoff_prev: float,
    discharge_current: float,
    discharge_previous: float,
    beta: float = BETA,
) -> float:
    """
    Applies one step of the Lyne-Hollick recursive digital filter.

    This function calculates the quick-flow (runoff) for the current time step
    based on the runoff from the previous step and the change in total discharge.
    It is the core equation of the baseflow separation algorithm.

    Args:
        runoff_prev (float): The calculated runoff from the previous time step.
        discharge_current (float): The total stream discharge at the current time step.
        discharge_previous (float): The total stream discharge at the previous time step.
        beta (float, optional): The filter parameter, which controls the amount of
            smoothing. A higher value results in a more stable baseflow.
            Defaults to BETA (0.98).

    Returns:
        float: The estimated runoff for the current time step.
    """
    return beta * runoff_prev + 0.5 * (1 + beta) * (
        discharge_current - discharge_previous
    )


def separate_baseflow_single(q: Series, beta: float = BETA) -> DataFrame:
    """
    Performs a single forward pass of the Lyne-Hollick filter over a discharge series.

    This function iterates through a time series of discharge data, applying the
    `runoff_filter` at each step to estimate the runoff component. The baseflow is
    then calculated as the difference between the total discharge and the runoff.

    The filter is designed to handle missing data (NaNs) by resetting its state,
    allowing it to process time series with gaps. At the beginning of a continuous
    data block, the initial runoff is assumed to be zero.

    Args:
        q (Series): A pandas Series with a DatetimeIndex containing the total
            discharge time series.
        beta (float, optional): The filter parameter to be used in the recursive
            filter. Defaults to BETA (0.98).

    Returns:
        DataFrame: A pandas DataFrame with the same index as the input Series,
            containing the following columns:
            - 'discharge': The original discharge values.
            - 'baseflow': The calculated baseflow component.
            - 'runoff': The calculated runoff (quick-flow) component.
            - 'ratio': The ratio of runoff to baseflow.
    """
    if q.empty:
        return DataFrame()

    q_values: np.ndarray = q.to_numpy()
    runoff_values: np.ndarray = np.full(len(q), np.nan)

    runoff_prev: float = 0.0
    discharge_prev: float = np.nan

    i: int
    discharge_current: float
    for i, discharge_current in enumerate(q_values):
        if np.isnan(discharge_current):
            discharge_prev = np.nan  # Reset for the next block
            continue

        if np.isnan(discharge_prev):  # This is the start of a new block
            runoff_current = 0.0
        else:
            runoff_current = runoff_filter(
                runoff_prev, discharge_current, discharge_prev, beta
            )

        # Constrain runoff to be between 0 and the current discharge
        runoff_current = max(0.0, min(runoff_current, discharge_current))

        runoff_values[i] = runoff_current

        # Update for the next iteration
        runoff_prev = runoff_current
        discharge_prev = discharge_current

    runoff = Series(runoff_values, index=q.index, name="runoff")
    baseflow = q - runoff
    baseflow.name = "baseflow"

    # The ratio is runoff/baseflow. Avoid division by zero.
    ratio = (runoff / baseflow).replace([np.inf, -np.inf], np.nan)
    ratio.name = "ratio"

    discharge = q.copy()
    discharge.name = "discharge"

    return pd.concat([discharge, baseflow, runoff, ratio], axis=1)


def separate_baseflow(
    q: Series,
    n_passes: int = 3,
    beta: float = BETA,
    interpolate: bool = True,
    interp_method: str = "linear",
) -> DataFrame:
    """
    Separates baseflow from a discharge series using a multi-pass digital filter.

    This function applies the Lyne-Hollick recursive digital filter multiple times
    to a discharge time series. A common practice is to use three passes:
    1. A forward pass to estimate baseflow.
    2. A backward pass on the resulting baseflow to correct for phase shifts.
    3. A final forward pass on the result of the backward pass for further smoothing.

    This multi-pass approach generally yields a more robust and physically
    plausible baseflow separation than a single pass. An odd number of passes
    is recommended to ensure the final pass is in the forward direction.

    To mitigate edge effects at the beginning and end of the time series, this
    function pads the data by prepending the first 30 data points in reverse
    order and appending the last 30 data points in reverse order. These padded
    sections are removed before returning the final result.

    The function can also optionally interpolate missing values (NaNs) in the
    input series before applying the filter.

    Args:
        q (Series): A pandas Series with a DatetimeIndex containing the total
            discharge time series.
        n_passes (int, optional): The total number of filter passes to perform.
            An odd number (e.g., 3) is recommended. Defaults to 3.
        beta (float, optional): The filter parameter. Defaults to BETA (0.98).
        interpolate (bool, optional): If True, interpolates missing values in
            the discharge series before filtering. Defaults to True.
        interp_method (str, optional): The interpolation method to use if
            `interpolate` is True. See pandas.Series.interpolate for options.
            Defaults to "linear".

    Returns:
        DataFrame: A pandas DataFrame with the same index as the input Series,
            containing the final separated components:
            - 'discharge': The original discharge values (interpolated if specified).
            - 'baseflow': The final calculated baseflow.
            - 'runoff': The final calculated runoff.
            - 'ratio': The ratio of runoff to baseflow.
    """
    is_interp: Series = q.isna()
    is_interp.name = "is_interpolated"
    q = q.interpolate(method=interp_method) if interpolate else q.copy()  # type: ignore

    if n_passes % 2 == 0:
        print("It is recommended that you use an odd number of passes")

    first_part = q[0:30][::-1]
    last_part = q[-30:][::-1]

    q = pd.concat([first_part, q, last_part])

    baseflow: Series = q.copy()[::-1]

    for _ in range(1, n_passes + 1):
        baseflow = baseflow[::-1]
        components: DataFrame = separate_baseflow_single(baseflow, beta=beta)
        baseflow = components["baseflow"]

    runoff: Series = q - baseflow
    runoff.name = "runoff"
    ratio: Series = runoff / baseflow
    ratio.name = "ratio"
    discharge: Series = q.copy()
    discharge.name = "discharge"

    return pd.concat(
        [discharge[30:-30], baseflow[30:-30], runoff[30:-30], ratio[30:-30], is_interp],
        axis=1,
    )
