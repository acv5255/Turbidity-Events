import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing import Final, Optional, TypedDict
from pandas import Timestamp, Series, DataFrame
import pandas as pd
from scipy.signal import find_peaks  # type: ignore

from .hysteresis import calculate_hysteresis_index  # type: ignore


# ==== Types ==== #
class EventMetrics(TypedDict):
    site_no: str
    start_date: Timestamp
    end_date: Timestamp
    init_turb: float
    max_turb: float
    min_turb: float
    turb_increase: float
    turb_decrease: float
    turb_change: float
    init_discharge: float
    max_discharge: float
    discharge_increase: float
    max_ppt: float
    tot_ppt: float
    max_ratio: float
    event_length_hours: int
    discharge_threshold_value: (
        float  # The discharge value defining the end of the event
    )
    delineated_event_length_hours: int
    num_discharge_measurements: int
    num_turb_measurements: int
    num_ppt_measurements: int
    num_interp: int
    hysteresis_index: float


class QuantifiedEvents(TypedDict):
    labeled_df: DataFrame
    metrics_df: DataFrame
    hysteresis_df: DataFrame


# =============== #

# ==== Constants ==== #
RUNOFF_THRESHOLD: Final[float] = 0.1
DISCHARGE_THRESHOLD: Final[float] = 0.1  # Previously 0.05
RATIO_THRESHOLD: Final[float] = 0.25  # Previously 0.05
PEAK_PROMINENCE: Final[float] = (
    0.25  # The default prominence to use when picking out peaks
)
WINDOW_SIZE: Final[int] = 5
RUNOFF_DIFF_THRESHOLD: Final[float] = (
    0.001  # Rolling averaged derivative to cut off the events by to prevent long tails
)
FINAL_DISCHARGE_MULTIPLIER: Final[float] = 1.1
PERCENTILE_THRESHOLD: Final[float] = 0.9
# =================== #


def find_relative_minima(data: ArrayLike) -> NDArray:
    """
    Finds the indices of relative minimum points in a time series,
    correctly handling plateaus (consecutive identical values at a minimum).

    A point (or a plateau) is considered a relative minimum if the values
    immediately before it are strictly greater, and the values immediately
    after it are strictly greater. If the series starts or ends with a
    decreasing/increasing trend, the first/last point can also be a minimum.

    Parameters
    ----------
    data : array_like
        The input time series (1D array or list of numbers).

    Returns
    -------
    numpy.ndarray
        An array of integer indices where relative minima occur.
        If a plateau is a minimum, all indices within that plateau are returned.

    Examples
    --------
    >>> find_relative_minima_with_plateaus([3, 2, 1, 1, 1, 2, 3])
    array([2, 3, 4])

    >>> find_relative_minima_with_plateaus([1, 2, 3])
    array([0])

    >>> find_relative_minima_with_plateaus([3, 2, 1])
    array([2])

    >>> find_relative_minima_with_plateaus([1, 1, 1, 2, 3])
    array([0, 1, 2])

    >>> find_relative_minima_with_plateaus([3, 2, 1, 1, 1])
    array([2, 3, 4])

    >>> find_relative_minima_with_plateaus([1, 1, 1])
    array([0, 1, 2])

    >>> find_relative_minima_with_plateaus([1, 2, 1, 2, 1])
    array([0, 2, 4])

    >>> find_relative_minima_with_plateaus([5])
    array([0])

    >>> find_relative_minima_with_plateaus([])
    array([], dtype=int)
    """
    data = np.asarray(data)
    n = len(data)

    if n == 0:
        return np.array([], dtype=int)

    # Step 1: Create a "flattened" version of the time series
    # and map original indices to the flattened version.
    # `flattened_data` will contain unique consecutive values.
    # `original_indices_map` will store the starting index in `data`
    # for each value in `flattened_data`.

    flattened_data = [data[0]]
    original_indices_map = [0]

    for i in range(1, n):
        if data[i] != data[i - 1]:
            flattened_data.append(data[i])
            original_indices_map.append(i)

    flattened_data = np.array(flattened_data)  # type: ignore
    original_indices_map = np.array(original_indices_map)  # type: ignore

    # Handle trivial cases after flattening
    if len(flattened_data) == 1:
        # If after flattening, there's only one point, it means the entire original series
        # was a single plateau or a single point. All points are considered minima.
        return np.arange(n)

    # Step 2: Find relative minima in the flattened data
    # A point `f_data[i]` is a minimum if `f_data[i-1] > f_data[i] < f_data[i+1]`
    minima_in_flattened_indices = []

    # Check if the first element of the flattened series is a minimum
    if flattened_data[0] < flattened_data[1]:
        minima_in_flattened_indices.append(0)

    # Check interior elements of the flattened series
    for i in range(1, len(flattened_data) - 1):
        if (
            flattened_data[i - 1] > flattened_data[i]
            and flattened_data[i] < flattened_data[i + 1]
        ):
            minima_in_flattened_indices.append(i)

    # Check if the last element of the flattened series is a minimum
    if flattened_data[-1] < flattened_data[-2]:
        minima_in_flattened_indices.append(len(flattened_data) - 1)

    # Step 3: Map the flattened minima indices back to the original series indices
    result_indices: list[int] = []
    for flat_idx in minima_in_flattened_indices:
        start_orig_idx = original_indices_map[flat_idx]

        # The end of the plateau in the original data is either
        # the start of the next distinct value minus 1, or
        # the very end of the original data array.
        if flat_idx + 1 < len(original_indices_map):
            end_orig_idx = original_indices_map[flat_idx + 1] - 1
        else:
            end_orig_idx = n - 1  # This is the last element of the original data

        # Add all indices within the identified plateau
        result_indices.extend(range(start_orig_idx, end_orig_idx + 1))

    return np.array(result_indices, dtype=int)


def label_events(
    df: DataFrame,
    ratio_threshold: float = RATIO_THRESHOLD,
    runoff_threshold: float = RUNOFF_THRESHOLD,
    peak_prominence: float = PEAK_PROMINENCE,
    window_size: int = WINDOW_SIZE,
    runoff_diff_threshold: float = RUNOFF_DIFF_THRESHOLD,
    q_percentile_threshold: float = PERCENTILE_THRESHOLD,
) -> DataFrame:
    """Delineates and labels hydrologic events from a time series DataFrame.

    This function processes a DataFrame containing hydrologic time series data
    (specifically discharge, runoff, and runoff-to-baseflow ratio) to identify
    and label distinct storm events. The process involves two main steps:

    1.  **Initial Event Identification**: It first identifies continuous periods
        where both the runoff and the runoff-to-baseflow ratio exceed specified
        thresholds. These periods are considered potential events.

    2.  **Peak-based Event Splitting**: It then examines each potential event. If
        an event's discharge profile contains multiple significant peaks (as
        determined by `scipy.signal.find_peaks`), the event is split into
        smaller, individual events. The split points are chosen at the lowest
        discharge value between consecutive peaks.

    Events are assigned a unique, sequential integer `event_number`, starting from 0.
    Time steps that are not part of any event are assigned an `event_number` of -1.

    Args:
        df (DataFrame): A pandas DataFrame with a DatetimeIndex. It must contain
            'runoff', 'ratio', and 'discharge' columns.
        ratio_threshold (float, optional): The minimum absolute runoff-to-baseflow
            ratio required to be considered part of an event. Defaults to
            `RATIO_THRESHOLD`.
        runoff_threshold (float, optional): The minimum absolute runoff value
            required to be considered part of an event. Defaults to
            `RUNOFF_THRESHOLD`.
        peak_prominence (float, optional): The prominence required to detect
            discharge peaks for splitting multi-peak events. See
            `scipy.signal.find_peaks` for details. Defaults to `PEAK_PROMINENCE`.
        q_percentile_threshold (float, optional): The maximum discharge in the the
            series must be greater than this percentile (between 0 and 1) of the
            total discharge series

    Returns:
        DataFrame: A new DataFrame with the same structure as the input `df`,
            but with an additional 'event_number' column that labels each
            time step according to the delineated event it belongs to.
    """
    # First, identify any potential events
    ratio = df.ratio.copy()
    runoff = df.runoff.copy()
    runoff_diff: Series = (
        df.runoff.rolling(window=window_size, center=True).mean().diff().fillna(0)
    )

    q_threshold: float = df.discharge.quantile(q_percentile_threshold)

    event_mask: Series = (
        (ratio.abs() < ratio_threshold)
        & (runoff.abs() < runoff_threshold)
        & (runoff_diff.abs() < runoff_diff_threshold)
        & (df.discharge > DISCHARGE_THRESHOLD)
        & (df.discharge.max() >= q_threshold)
    )

    ratio[event_mask] = 0
    groups = (ratio == 0).cumsum()[ratio != 0]
    new_df = df.assign(event_number=groups).copy()
    new_df["event_number"] = new_df["event_number"].fillna(-1)
    new_df["event_number"] = new_df["event_number"].astype(int)

    # Next, iterate iterate through the groups and determine
    # whether any events need to be split up into multiple events
    new_event_number: int = 0
    event_dfs: list[DataFrame] = []

    failed_num = []
    for ev_ind, event_group in new_df.groupby("event_number"):
        # print(f"Starting {ev_ind}")
        if ev_ind < 0:  # type: ignore
            event_dfs.append(event_group)
        elif len(event_group) < 3:
            event_dfs.append(event_group.assign(event_number=-1))
        else:
            prom = peak_prominence
            got_peaks = False

            peaks: np.ndarray = np.array([])
            while not got_peaks:
                peaks, _ = find_peaks(event_group["discharge"], prominence=prom)
                if peaks.size > 0:
                    got_peaks = True
                    continue
                if prom <= 0.0005:
                    # print(f"Failed to find events for index {ev_ind}")
                    failed_num.append(ev_ind)
                    break

                prom = 0.5 * prom

            if not got_peaks:  # Failed to get peaks
                event_group = event_group.assign(event_number=-1)
                event_dfs.append(event_group)
                continue

            if len(peaks) == 0:  # There are no peaks found
                event_group = event_group.assign(event_number=-1)
                event_dfs.append(event_group)
                continue
            elif len(peaks) == 1:  # There is only a single
                event_dfs.append(event_group.assign(event_number=new_event_number))  # type: ignore
                new_event_number += 1
            else:
                highlighted = event_group.index[peaks]

                break_points = []
                for left_ind, right_ind in zip(highlighted[:-1], highlighted[1:]):
                    sub_df: DataFrame = event_group.loc[left_ind:right_ind]

                    break_point = sub_df[
                        "discharge"
                    ].idxmin()  # Break at the minimum discharge
                    break_points.append(break_point)

                event_dfs.append(
                    event_group.loc[: break_points[0]].assign(  # type: ignore
                        event_number=new_event_number
                    )  # type: ignore
                )
                new_event_number += 1

                for left_boundary, right_boundary in zip(
                    break_points[0:-1], break_points[1:]
                ):
                    event_dfs.append(
                        event_group.loc[left_boundary:right_boundary].assign(  # type: ignore
                            event_number=new_event_number
                        )
                    )
                    new_event_number += 1

                event_dfs.append(
                    event_group.loc[break_points[-1] :].assign(  # type: ignore
                        event_number=new_event_number
                    )
                )
                new_event_number += 1

    # Now, look over the event dataframes to see if anything should be removed

    full_df: DataFrame = pd.concat(event_dfs).sort_index()

    return full_df


def quantify_single_event(
    site_no: str, df: DataFrame
) -> Optional[tuple[EventMetrics, DataFrame]]:
    """Calculates a comprehensive set of metrics for a single hydrologic event.

    This function takes a DataFrame representing the time series data for one
    delineated event and computes various summary statistics that characterize
    the event's magnitude and dynamics. These metrics include changes in
    discharge and turbidity, precipitation characteristics, and data quality
    indicators.

    The input DataFrame is expected to be a contiguous time series for a single
    event, as produced by the event delineation logic.

    Args:
        site_no (str): The unique identifier for the monitoring site.
        df (DataFrame): A pandas DataFrame containing the time series data for
            the event. It must have a DatetimeIndex and include the following
            columns: 'discharge', 'turbidity_fnu', 'ppt_kg_m2', and 'ratio'.

    Returns:
        EventMetrics: A TypedDict containing the following key-value pairs:
            - site_no (str): The site identifier.
            - start_date (Timestamp): Timestamp of the event's beginning.
            - end_date (Timestamp): Timestamp of the event's end.
            - init_turb (float): Turbidity at the start of the event.
            - max_turb (float): Peak turbidity during the event.
            - turb_increase (float): The absolute increase in turbidity (max - init).
            - init_discharge (float): Discharge at the start of the event.
            - max_discharge (float): Peak discharge during the event.
            - discharge_increase (float): The absolute increase in discharge (max - init).
            - max_ppt (float): Maximum hourly precipitation during the event.
            - tot_ppt (float): Total precipitation volume during the event.
            - max_ratio (float): The maximum ratio of runoff to baseflow.
            - event_length_hours (int): The total duration of the event in hours, calculated from the threshold value
            - discharge_threshold_value (float): The discharge value defining the end of the event
            - delineated_event_length_hours (int): The total length of the event, not necessarily the length of the actual event. This might have a long tail
            - num_discharge_measurements (int): Count of valid discharge points.
            - num_turb_measurements (int): Count of valid turbidity points.
            - num_ppt_measurements (int): Count of valid precipitation points.
            - num_interp (int): Number of interpolated discharge points
        DataFrame: the data of the actual delineated event, not just the metrics. Useful for plotting hysteresis
    """

    q: Series = df["discharge"].sort_index().copy()  # Index is datetime
    q_mask: Series = q >= 0
    q_mask.index = [i for i in range(len(q_mask))]  # type: ignore
    # if q_mask.sum() == 0:
    #     return None

    start_ind: int = q_mask.idxmax()  # type: ignore
    q_mask.iloc[start_ind:] = True
    df = df[[bool(x) for x in q_mask]]  # type: ignore
    delineated_eventh_length: int = len(df)

    q = df.discharge.sort_index().copy()
    q.index = np.arange(1, len(q) + 1)  # type: ignore
    event_length: int = 0
    init_discharge: float = q.iloc[0]
    max_discharge: float = q.max()
    discharge_increase: float = max_discharge - init_discharge
    thresh: float = max(FINAL_DISCHARGE_MULTIPLIER * init_discharge, 0.05 * q.max())
    for val in q.iloc[event_length:]:
        if val < thresh:
            break
        else:
            event_length += 1
    start_date: Timestamp = df.index.min()
    end_date = df.index[event_length - 1]

    q = df.discharge[start_date:end_date]
    turb: Series = df.turbidity_fnu[start_date:end_date]

    # Turbidity metrics
    init_turb: float = turb.iloc[0]
    max_turb: float = turb.max()
    min_turb: float = turb.min()
    turb_increase: float = max_turb - init_turb
    turb_decrease: float = init_turb - min_turb
    max_ppt: float = df["ppt_kg_m2"].max()
    tot_ppt: float = df["ppt_kg_m2"].sum()
    max_ratio: float = df["ratio"].max()
    num_discharge_measurements: int = q.count()
    num_turb_measurements: int = turb.count()
    num_ppt_measurements: int = df["ppt_kg_m2"].count()

    event_metrics: EventMetrics = {
        "site_no": site_no,
        "start_date": start_date,
        "end_date": end_date,
        "init_turb": init_turb,
        "max_turb": max_turb,
        "min_turb": min_turb,
        "turb_increase": turb_increase,
        "turb_decrease": turb_decrease,
        "turb_change": turb_increase if turb_increase > 0.1 else -turb_decrease,
        "init_discharge": init_discharge,
        "max_discharge": max_discharge,
        "discharge_increase": discharge_increase,
        "max_ppt": max_ppt,
        "tot_ppt": tot_ppt,
        "max_ratio": max_ratio,
        "event_length_hours": event_length,
        "delineated_event_length_hours": delineated_eventh_length,
        "discharge_threshold_value": thresh,
        "num_discharge_measurements": num_discharge_measurements,
        "num_turb_measurements": num_turb_measurements,
        "num_ppt_measurements": num_ppt_measurements,
        "num_interp": df.is_interpolated.sum(),
        "hysteresis_index": calculate_hysteresis_index(q, turb),
    }

    sub_df = df.loc[:end_date]

    return event_metrics, sub_df


def label_events_v2(
    df: DataFrame,
    ratio_threshold: float = RATIO_THRESHOLD,
    runoff_threshold: float = RUNOFF_THRESHOLD,
    discharge_threshold: float = DISCHARGE_THRESHOLD,
) -> DataFrame:
    # First, identify any potential events
    ratio = df.ratio.copy()
    runoff = df.runoff.copy()

    event_mask: Series = (
        (ratio.abs() < ratio_threshold)
        & (runoff.abs() < runoff_threshold)
        & (df.discharge > discharge_threshold)
    )

    ratio[event_mask] = 0
    groups = (ratio == 0).cumsum()[ratio != 0]
    new_df = df.assign(event_number=groups).copy()
    new_df["event_number"] = new_df["event_number"].fillna(-1)
    new_df["event_number"] = new_df["event_number"].astype(int)

    # Next, iterate iterate through the groups and determine
    # whether any events need to be split up into multiple events
    new_event_number: int = 0
    event_dfs: list[DataFrame] = []
    for _, ev_df in new_df.groupby("event_number"):
        minimums = find_relative_minima(ev_df.discharge)
        dates = ev_df.index[minimums]
        periods = (
            [(ev_df.index[0], dates[0] - pd.Timedelta(hours=1))]
            + [
                (start, end - pd.Timedelta(hours=1))
                for start, end in zip(dates[0:-1], dates[1:])
            ]
            + [(dates[-1], ev_df.index.max())]
        )

        # Middle events
        for start, end in periods:
            sub_df = ev_df[start:end]
            if len(sub_df) > 2:
                event_dfs.append(sub_df.assign(event_number=new_event_number))
                new_event_number += 1
            else:
                event_dfs.append(sub_df.assign(event_number=-1))
    # Now, look over the event dataframes to see if anything should be removed
    full_df: DataFrame = pd.concat(event_dfs).sort_index()

    return full_df


def quantify_event_metrics_v2(
    site_no: str,
    df: DataFrame,
    ratio_threshold: float = RATIO_THRESHOLD,
    runoff_threshold: float = RUNOFF_THRESHOLD,
    discharge_threshold: float = DISCHARGE_THRESHOLD,
) -> QuantifiedEvents:
    """Delineates and quantifies all hydrologic events within a time series.

    This function serves as a high-level workflow orchestrator. It first
    identifies and separates individual storm events from a continuous time
    series by calling the `label_events` function. This delineation is based
    on runoff/baseflow thresholds and discharge peak analysis.

    After labeling, it iterates through each distinct event and computes a
    comprehensive set of summary metrics by calling `quantify_single_event`.
    The final output is a DataFrame where each row summarizes one hydrologic
    event.

    Args:
        site_no (str): The unique identifier for the monitoring site. This is
            used to label the events in the final output.
        df (DataFrame): A pandas DataFrame with a DatetimeIndex containing the
            full time series data for the site. It must include 'discharge',
            'runoff', 'ratio', 'turbidity_fnu', and 'ppt_kg_m2' columns.
        ratio_threshold (float, optional): The minimum runoff-to-baseflow ratio
            for a time step to be considered part of an event. Passed to
            `label_events`. Defaults to `RATIO_THRESHOLD`.
        runoff_threshold (float, optional): The minimum runoff value for a time
            step to be considered part of an event. Passed to `label_events`.
            Defaults to `RUNOFF_THRESHOLD`.
        peak_prominence (float, optional): The prominence for discharge peaks
            used to split multi-peak events. Passed to `label_events`.
            Defaults to `PEAK_PROMINENCE`.

    Returns:
        QuantifiedEvents: A TypedDict containing two DataFrames:
            - 'labeled_df' (DataFrame): A copy of the input `df` with an
              additional 'event_number' column that labels each time step.
            - 'metrics_df' (DataFrame): A DataFrame where each row summarizes a
              single delineated event. The columns consist of the various metrics
              defined in the `EventMetrics` TypedDict.
    """
    updated_df: DataFrame = label_events_v2(
        df,
        ratio_threshold=ratio_threshold,
        runoff_threshold=runoff_threshold,
        discharge_threshold=discharge_threshold,
    )

    ev_df = updated_df.loc[updated_df["event_number"] >= 0].sort_index()

    metric_res: list[Optional[tuple[EventMetrics, DataFrame]]] = []
    for _, event_group in ev_df.groupby("event_number"):
        metric_res.append(quantify_single_event(site_no, event_group))

    filtered_metrics: list[tuple[EventMetrics, DataFrame]] = [
        x for x in metric_res if x is not None
    ]

    metrics: list[EventMetrics] = [x[0] for x in filtered_metrics]

    hyst_dfs: list[DataFrame] = [x[1] for x in filtered_metrics]

    return {
        "labeled_df": updated_df,
        "metrics_df": DataFrame(metrics),
        "hysteresis_df": pd.concat(hyst_dfs).assign(site_no=site_no)
        if hyst_dfs
        else DataFrame(),
    }


def quantify_event_metrics(
    site_no: str,
    df: DataFrame,
    ratio_threshold: float = RATIO_THRESHOLD,
    runoff_threshold: float = RUNOFF_THRESHOLD,
    peak_prominence: float = PEAK_PROMINENCE,
    window_size: int = WINDOW_SIZE,
    runoff_diff_threshold: float = RUNOFF_DIFF_THRESHOLD,
) -> QuantifiedEvents:
    """Delineates and quantifies all hydrologic events within a time series.

    This function serves as a high-level workflow orchestrator. It first
    identifies and separates individual storm events from a continuous time
    series by calling the `label_events` function. This delineation is based
    on runoff/baseflow thresholds and discharge peak analysis.

    After labeling, it iterates through each distinct event and computes a
    comprehensive set of summary metrics by calling `quantify_single_event`.
    The final output is a DataFrame where each row summarizes one hydrologic
    event.

    Args:
        site_no (str): The unique identifier for the monitoring site. This is
            used to label the events in the final output.
        df (DataFrame): A pandas DataFrame with a DatetimeIndex containing the
            full time series data for the site. It must include 'discharge',
            'runoff', 'ratio', 'turbidity_fnu', and 'ppt_kg_m2' columns.
        ratio_threshold (float, optional): The minimum runoff-to-baseflow ratio
            for a time step to be considered part of an event. Passed to
            `label_events`. Defaults to `RATIO_THRESHOLD`.
        runoff_threshold (float, optional): The minimum runoff value for a time
            step to be considered part of an event. Passed to `label_events`.
            Defaults to `RUNOFF_THRESHOLD`.
        peak_prominence (float, optional): The prominence for discharge peaks
            used to split multi-peak events. Passed to `label_events`.
            Defaults to `PEAK_PROMINENCE`.

    Returns:
        QuantifiedEvents: A TypedDict containing two DataFrames:
            - 'labeled_df' (DataFrame): A copy of the input `df` with an
              additional 'event_number' column that labels each time step.
            - 'metrics_df' (DataFrame): A DataFrame where each row summarizes a
              single delineated event. The columns consist of the various metrics
              defined in the `EventMetrics` TypedDict.
    """
    updated_df: DataFrame = label_events(
        df,
        ratio_threshold=ratio_threshold,
        runoff_threshold=runoff_threshold,
        peak_prominence=peak_prominence,
        window_size=window_size,
        runoff_diff_threshold=runoff_diff_threshold,
    )

    ev_df = updated_df.loc[updated_df["event_number"] >= 0].sort_index()

    metric_res: list[Optional[tuple[EventMetrics, DataFrame]]] = []
    for _, event_group in ev_df.groupby("event_number"):
        metric_res.append(quantify_single_event(site_no, event_group))

    filtered_metrics: list[tuple[EventMetrics, DataFrame]] = [
        x for x in metric_res if x is not None
    ]

    metrics: list[EventMetrics] = [x[0] for x in filtered_metrics]

    hyst_dfs: list[DataFrame] = [x[1] for x in filtered_metrics]

    return {
        "labeled_df": updated_df,
        "metrics_df": DataFrame(metrics),
        "hysteresis_df": pd.concat(hyst_dfs).assign(site_no=site_no)
        if hyst_dfs
        else DataFrame(),
    }


def next_point(ser: Series, ind: int) -> tuple[bool, int]:
    x: float = ser.iloc[ind]
    x_l: float = ser.iloc[ind - 1]
    x_r: float = ser.iloc[ind + 1]
    if x_r > x:
        return False, ind + 1
    elif x_l > x:
        return False, ind - 1
    else:
        return True, ind


def delineate_events(
    df: DataFrame,
    ratio_threshold: float = 3.0,
    peak_distance_hours: int = 4,
    window_size: int = 3,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Delineates hydrologic events from a time series dataframe.

    Events are identified by peaks in a ratio series and delineated by finding
    the local minima in a runoff series on either side of the peak. Overlapping
    events are merged.

    Args:
        df (pd.DataFrame): DataFrame with a datetime index and columns
                               'ratio' and 'runoff'.
        ratio_threshold (float): The minimum value of the 'ratio' column to be
                                 considered an event peak. Defaults to 3.0.
        peak_distance_hours (int): The minimum number of hours required between
                                   peaks. Defaults to 12.

    Returns:
        list: A list of tuples, where each tuple contains the start and end
              timestamp of a distinct hydrologic event.
    """
    # Smooth the runoff series to reduce noise when finding minima
    # A small window (e.g., 3 hours) is often sufficient.
    smoothed_runoff = (
        df["runoff"].rolling(window=window_size, center=True, min_periods=1).mean()
    )

    # 1. Find peaks in the ratio series
    peak_indices, _ = find_peaks(
        df["ratio"], height=ratio_threshold, distance=peak_distance_hours
    )

    if len(peak_indices) == 0:
        return []

    # 2. Delineate the start and end for each peak
    events = []
    raw_discharge: Series = df["discharge"]
    rolling_discharge: Series[float] = raw_discharge.rolling(
        window=window_size, center=True, min_periods=1
    ).mean()  # type: ignore
    q_ser = rolling_discharge
    peak_idx: int
    for peak_idx in peak_indices:  # type: ignore
        # Search backward for the start of the rising limb
        # Search backward for the start of the rising limb
        at_peak: bool
        discharge_peak_loc: int = peak_idx
        at_peak, discharge_peak_loc = next_point(q_ser, discharge_peak_loc)

        counter: int = 0
        while not at_peak:
            at_peak, discharge_peak_loc = next_point(q_ser, discharge_peak_loc)
            counter += 1

            # if counter >= 25:
            #     raise RuntimeError("Can't find the peak")

        # Get the integer location of the true discharge peak
        # discharge_peak_loc = q_ser.index.get_loc(window.idxmax())
        start_loc: int = discharge_peak_loc  # type: ignore
        while start_loc > 0 and not (q_ser.iloc[start_loc - 1] > q_ser.iloc[start_loc]):
            start_loc -= 1

        # Search forward for the end of the falling limb (local minimum)
        end_loc: int = discharge_peak_loc  # type: ignore
        while end_loc < len(q_ser) - 1 and not (
            q_ser.iloc[end_loc] < q_ser.iloc[end_loc + 1]
        ):
            end_loc += 1

        if df[start_loc:end_loc].discharge.max() >= 0.1:
            events.append((df.index[start_loc], df.index[end_loc]))

    # 3. Merge overlapping events
    if not events:
        return []

    # Sort events by their start time
    events.sort(key=lambda x: x[0])

    return events


def label_events_v3(
    df: DataFrame,
    ratio_threshold: float = 3.0,
    peak_distance_hours: int = 4,
    window_size: int = 3,
) -> DataFrame:
    """
    Define hydrologic events using a newer method based on peaks
    """
    # Find the event periods
    event_periods: list[tuple[Timestamp, Timestamp]] = delineate_events(
        df,
        ratio_threshold=ratio_threshold,
        peak_distance_hours=peak_distance_hours,
        window_size=window_size,
    )

    # Set the values
    df = df.copy()
    df["event_number"] = -1

    i: int
    start: Timestamp
    end: Timestamp
    for i, (start, end) in enumerate(event_periods):
        df.loc[start:end, "event_number"] = i

    return df


def quantify_event_metrics_v3(
    site_no: str,
    df: DataFrame,
    ratio_threshold: float = 3.0,
    peak_distance_hours: int = 4,
    window_size: int = 3,
) -> QuantifiedEvents:
    """Delineates and quantifies all hydrologic events within a time series.

    This function serves as a high-level workflow orchestrator. It first
    identifies and separates individual storm events from a continuous time
    series by calling the `label_events` function. This delineation is based
    on runoff/baseflow thresholds and discharge peak analysis.

    After labeling, it iterates through each distinct event and computes a
    comprehensive set of summary metrics by calling `quantify_single_event`.
    The final output is a DataFrame where each row summarizes one hydrologic
    event.

    Args:
        site_no (str): The unique identifier for the monitoring site. This is
            used to label the events in the final output.
        df (DataFrame): A pandas DataFrame with a DatetimeIndex containing the
            full time series data for the site. It must include 'discharge',
            'runoff', 'ratio', 'turbidity_fnu', and 'ppt_kg_m2' columns.
        ratio_threshold (float, optional): The minimum runoff-to-baseflow ratio
            for a time step to be considered part of an event. Passed to
            `label_events`. Defaults to `RATIO_THRESHOLD`.

    Returns:
        QuantifiedEvents: A TypedDict containing two DataFrames:
            - 'labeled_df' (DataFrame): A copy of the input `df` with an
              additional 'event_number' column that labels each time step.
            - 'metrics_df' (DataFrame): A DataFrame where each row summarizes a
              single delineated event. The columns consist of the various metrics
              defined in the `EventMetrics` TypedDict.
    """
    updated_df: DataFrame = label_events_v3(
        df,
        ratio_threshold=ratio_threshold,
        peak_distance_hours=peak_distance_hours,
        window_size=window_size,
    )

    ev_df = updated_df.loc[updated_df["event_number"] >= 0].sort_index()

    metric_res: list[Optional[tuple[EventMetrics, DataFrame]]] = []
    for _, event_group in ev_df.groupby("event_number"):
        metric_res.append(quantify_single_event(site_no, event_group))

    filtered_metrics: list[tuple[EventMetrics, DataFrame]] = [
        x for x in metric_res if x is not None
    ]

    metrics: list[EventMetrics] = [x[0] for x in filtered_metrics]

    hyst_dfs: list[DataFrame] = [x[1] for x in filtered_metrics]

    return {
        "labeled_df": updated_df,
        "metrics_df": DataFrame(metrics),
        "hysteresis_df": pd.concat(hyst_dfs).assign(site_no=site_no)
        if hyst_dfs
        else DataFrame(),
    }
