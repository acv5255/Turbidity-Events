from pandas import DataFrame


def resample_hourly(df: DataFrame) -> DataFrame:
    """
    Resamples high-resolution data to hourly data using a forward-looking window.

    Each hourly timestamp in the output (e.g., 01:00:00) represents the
    mean of all measurements that occurred within the following hour, i.e.,
    from 01:00:00 up to (but not including) 02:00:00.

    This is equivalent to using pandas' `resample('h').mean()`.

    Args:
        df (DataFrame): A pandas DataFrame with a DatetimeIndex and one or more
            data columns to be resampled.

    Returns:
        A new DataFrame with hourly data, timestamped on the hour.
        NaN will be present for hours where no data falls into the window.
    """
    return df.resample("h", label="left", closed="left", origin="start_day").mean()
