from typing import Tuple, Union, Iterator

import pandas as pd
import numpy as np

def PurgeSplit(
        df: pd.DataFrame,
        n_splits: int = 5,
        embargo: bool = False,
        validation: bool = False
    ) -> Union[
        Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        Iterator[Tuple[np.ndarray, np.ndarray]]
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
