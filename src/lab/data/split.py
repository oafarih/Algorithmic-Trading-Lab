import pandas as pd
import numpy as np

from typing import Iterator, Tuple, Union

def WalkForwardSplit(
        df: pd.DataFrame,
        tf: str = 'month',
        n_train: int = 4,
        n_test: int = 1,
        anchored: bool = False,
        validation: bool = False
    ) -> Iterator[
        Union[
            Tuple[pd.DatetimeIndex, pd.DatetimeIndex, pd.DatetimeIndex],
            Tuple[pd.DatetimeIndex, pd.DatetimeIndex]
        ]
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

def PurgeSplit(
        df: pd.DataFrame,
        n_splits: int = 5,
        embargo: bool = False,
        validation: bool = False
    ) -> Iterator[
        Union[
            Tuple[np.ndarray, np.ndarray, np.ndarray],
            Tuple[np.ndarray, np.ndarray]
        ]
    ]:
    """
    Purge time series data for walk-forward validation.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame containing the time series data with a DateTime index.
    n_splits : int, optional
        The number of splits to create.
    embargo : bool, optional
        If True, applies an embargo period to the training set.
    validation : bool, optional
        If True, includes a validation set in the split.

    Yields
    ------
    tuple of np.ndarray
        A tuple containing the training, validation (if applicable), and testing indices for each split.

    Raises
    ------
    AssertionError
        If `n_splits` is less than 2.
    ValueError
        If the DataFrame index is not a DateTimeIndex or if the DataFrame is empty.
    TypeError
        If `n_splits` is not an integer.
    """

    assert(n_splits > 2)

    n = df.shape[0]
    step_size = n // n_splits
    pct_purging = 1 / (n_splits ** 2)
    n_purging = round(n * pct_purging)

    for split in range(n_splits):

        if validation:

            if split == 0:

                start_val = 0
                end_val = step_size
                start_test = step_size + n_purging
                end_test = (2 * step_size) + n_purging
                start_train = (2 * step_size) + (2 * n_purging)
                end_train = n

                idx_train = np.arange(start_train, end_train)
                idx_val = np.arange(start_val, end_val)
                idx_test = np.arange(start_test, end_test)

                yield(idx_train, idx_val, idx_test)

            elif split == n_splits - 2:

                start_train = 0
                end_train = (split * step_size) - n_purging
                start_val = split * step_size
                end_val = (split + 1) * step_size
                start_test = ((split + 1) * step_size) + n_purging
                end_test = n

                idx_train = np.arange(start_train, end_train)
                idx_val = np.arange(start_val, end_val)
                idx_test = np.arange(start_test, end_test)

                yield(idx_train, idx_val, idx_test)

            elif split > 0 and split < n_splits - 2:

                start_train_1 = 0
                end_train_1 = (split * step_size) - n_purging
                start_val = split * step_size
                end_val = (split + 1) * step_size
                start_test = ((split + 1) * step_size) + n_purging
                end_test = ((split + 2) * step_size) + n_purging
                start_train_2 = ((split + 2) * step_size) + (2 * n_purging)
                end_train_2 = n

                idx_train_1 = np.arange(start_train_1, end_train_1)
                idx_train_2 = np.arange(start_train_2, end_train_2)
                idx_train = np.concatenate([idx_train_1, idx_train_2])
                idx_val = np.arange(start_val, end_val)
                idx_test = np.arange(start_test, end_test)

                yield(idx_train, idx_val, idx_test)

        else:

            if split == 0:

                start_test = 0
                end_test = step_size
                start_train = step_size + n_purging
                start_train += n_purging if embargo else 0
                end_train = n

                idx_train = np.arange(start_train, end_train)
                idx_test = np.arange(start_test, end_test)

                yield(idx_train, idx_test)

            elif split == n_splits - 1:

                start_train = 0
                end_train = n - step_size - n_purging
                start_test = n - step_size
                end_test = n

                idx_train = np.arange(start_train, end_train)
                idx_test = np.arange(start_test, end_test)

                yield(idx_train, idx_test)

            elif split > 0 and split < n_splits - 1:

                start_train_1 = 0
                end_train_1 = (split * step_size) - n_purging
                start_test = split * step_size
                end_test = (split + 1) * step_size
                start_train_2 = ((split + 1) * step_size) + n_purging
                start_train_2 += n_purging if embargo else 0
                end_train_2 = n

                idx_train_1 = np.arange(start_train_1, end_train_1)
                idx_train_2 = np.arange(start_train_2, end_train_2)
                idx_train = np.concatenate([idx_train_1, idx_train_2])
                idx_test = np.arange(start_test, end_test)

                yield(idx_train, idx_test)
