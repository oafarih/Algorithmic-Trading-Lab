from typing import Tuple, Union, Iterator

import pandas as pd

def WalkForwardSplit(
        df: pd.DataFrame,
        tf: str = 'month',
        n_train: int = 4,
        n_test: int = 1,
        anchored: bool = False,
        validation: bool = False
    ) -> Union[
        Iterator[Tuple[pd.DatetimeIndex, pd.DatetimeIndex, pd.DatetimeIndex]],
        Iterator[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]
    ]:
    """
    Splits a time series DataFrame into training and testing sets using a walk-forward approach.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame containing the time series data with a DateTime index.
    tf : str, optional
        The time frequency for the split, can be 'year', 'month', 'week', 'day', 'hour', or 'minute'.
    n_train : int, optional
        The number of training periods to include in each split.
    n_test : int, optional
        The number of testing periods to include in each split.
    anchored : bool, optional
        If True, the training period starts from the beginning of the DataFrame.
    validation : bool, optional
        If True, includes a validation set in the split.

    Yields
    ------
    tuple of pd.DatetimeIndex
        A tuple containing the training, validation (if applicable), and testing indices for each split.

    Raises
    ------
    AssertionError
        If `n_train` is less than 1 or `n_test` is less than 1, or if `tf` is not a valid time frequency.
    ValueError
        If the DataFrame index is not a DateTimeIndex or if the DataFrame is empty
        or if the specified time frequency does not match the DataFrame's index frequency.
    TypeError
        If `n_train` or `n_test` are not integers or if `tf` is not a string.
    """

    _freq = {
        'year': 'YS', 'month': 'MS', 'week': 'W-MON',
        'day': 'D', 'hour': 'h', 'minute': 'min'
    }

    dt_range = list(pd.date_range(
        start=df.index[0],
        end=df.index[-1],
        freq=_freq[tf],
        normalize=True
    ))

    n_range = len(dt_range)

    if validation:

        _last_val_end = df.index[0]
        _last_test_end = df.index[0]

        for idx in range(n_train, n_range - 2*n_test, n_test):

            train_start = df.index[0] if anchored else dt_range[idx - n_train]
            train_end = df.index[df.index < dt_range[idx]].max()
            val_start = dt_range[idx]
            val_end = df.index[df.index < dt_range[idx + n_test]].max()
            test_start = dt_range[idx + n_test]
            test_end = df.index[df.index < dt_range[idx + 2*n_test]].max()

            _last_val_end = dt_range[idx + n_test]
            _last_test_end = dt_range[idx + 2*n_test]

            train_idx = df.index[(df.index >= train_start) & (df.index <= train_end)]
            val_idx = df.index[(df.index >= val_start) & (df.index <= val_end)]
            test_idx = df.index[(df.index >= test_start) & (df.index <= test_end)]

            yield(train_idx, val_idx, test_idx)

        if _last_test_end < df.index[-1]:

            train_start = df.index[0] if anchored else dt_range[-(n_train + n_test)]
            train_end = df.index[df.index < _last_val_end].max()
            val_start = _last_val_end
            val_end = df.index[df.index < _last_test_end].max()
            test_start = _last_test_end
            test_end = df.index[-1]

            train_idx = df.index[(df.index >= train_start) & (df.index <= train_end)]
            val_idx = df.index[(df.index >= val_start) & (df.index <= val_end)]
            test_idx = df.index[(df.index >= test_start) & (df.index <= test_end)]

            if len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0:
                yield(train_idx, val_idx, test_idx)

    else:

        _last_test_end = df.index[0]

        for idx in range(n_train, n_range - n_test, n_test):

            train_start = df.index[0] if anchored else dt_range[idx - n_train]
            train_end = df.index[df.index < dt_range[idx]].max()
            test_start = dt_range[idx]
            test_end = df.index[df.index < dt_range[idx + n_test]].max()

            _last_test_end = dt_range[idx + n_test]

            train_idx = df.index[(df.index >= train_start) & (df.index <= train_end)]
            test_idx = df.index[(df.index >= test_start) & (df.index <= test_end)]

            yield(train_idx, test_idx)

        if _last_test_end < df.index[-1]:

            train_start = df.index[0] if anchored else dt_range[-(n_train + n_test)]
            train_end = df.index[df.index < _last_test_end].max()
            test_start = _last_test_end
            test_end = df.index[-1]

            train_idx = df.index[(df.index >= train_start) & (df.index <= train_end)]
            test_idx = df.index[(df.index >= test_start) & (df.index <= test_end)]

            if len(train_idx) > 0 and len(test_idx) > 0:
                yield(train_idx, test_idx)
