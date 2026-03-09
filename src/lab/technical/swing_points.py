import pandas as pd
import numpy as np
from scipy.signal import find_peaks

from lab.technical.technical_analysis import TechnicalAnalysis

class SwingPoints:
    """Class for detecting swing high/low points in price data."""

    def __init__(self, df: pd.DataFrame) -> None:
        """Initialize the SwingPoints class with data and rule"""

        self._index = df.index
        self._close = df['Close']
        self._open = df['Open']

        self.ta = TechnicalAnalysis(df)

    def swing_prominence(self, period: int = 10) -> pd.Series:
        '''
        Bull & Bear Labelling based on Swing Points Prominence

        Parameters
        ----------
        period : int
            The period to calculate the swing points prominence.

        Returns
        -------
        series : pd.Series
            The labelling signal based on the swing points prominence.
        '''

        tops = self._close.to_numpy()
        bottoms = -1 * self._close.to_numpy()
        prominence = self.ta.ATR(period=period, ma_type='SMA').to_numpy() * (1 + np.log(period))

        idx_tops, _ = find_peaks(x=tops, prominence=prominence)
        idx_bottoms, _ = find_peaks(x=bottoms, prominence=prominence)
        idx_tops = self._index.to_series().iloc[idx_tops]
        idx_bottoms = self._index.to_series().iloc[idx_bottoms]

        series = pd.Series(
            np.select([self._index.isin(idx_tops), self._index.isin(idx_bottoms)], [1, -1], default=np.nan),
            index=self._index, name=f'swing_prominence_{period}'
        )

        series = series.fillna(0).astype(int)
        return series

    def swing_retracement(self, period: int = 100, pct: float = 0.05, lookahead_bias: bool = True) -> pd.Series:
        '''
        Bull & Bear Labelling based on Swing Points Retracement

        Parameters
        ----------
        period : int
            The period to calculate the swing points retracement.
        pct : float
            The percentage to calculate the swing points retracement.
        lookahead_bias : bool
            If True, uses lookahead bias to find the exact swing points.
            If False, uses the first instance of pct retracement from the swing points.

        Returns
        -------
        series : pd.Series
            The labelling signal based on the swing points retracement.
        '''

        _close = self._close.copy().reset_index(drop=True)
        _index = _close.index

        price_range = _close.rolling(window=period, min_periods=1).agg(['min', 'max'])

        idx_tops = _close.rolling(window=period, min_periods=1)\
                                .apply(lambda x: x.idxmax(), raw=False)\
                                .loc[_close < price_range['max'] * (1 - pct)].dropna()
        idx_bottoms = _close.rolling(window=period, min_periods=1)\
                                .apply(lambda x: x.idxmin(), raw=False)\
                                .loc[_close > price_range['min'] * (1 + pct)].dropna()

        idx_tops = idx_tops.unique() if lookahead_bias else idx_tops.drop_duplicates(keep='first').index
        idx_bottoms = idx_bottoms.unique() if lookahead_bias else idx_bottoms.drop_duplicates(keep='first').index

        series = pd.Series(
            np.select([_index.isin(idx_tops), _index.isin(idx_bottoms)], [1, -1], default=np.nan),
            index=self._index, name=f'swing_retracement_{period}_{pct:.4f}'
        )

        series = series.fillna(0).astype(int)
        return series

    def swing_window(self, n_past: int = 10, n_future: int = 10, lookahead_bias: bool = True) -> pd.Series:
        '''
        Bull & Bear Labelling based on Rolling Window

        Parameters
        ----------
        n_past : int
            The number of past bars to calculate the rolling window.
        n_future : int
            The number of future bars to calculate the rolling window.
        lookahead_bias : bool
            If True, uses lookahead bias to find the exact swing points.
            If False, uses the first instance of the rolling window.

        Returns
        -------
        series : pd.Series
            The labelling signal based on the rolling window.
        '''
        #if not lookahead_bias:
        #    n_future = 0

        order = n_past + n_future
        window = []
        for i in range(1, n_past + 1):
            window.append(self._close.diff(i).apply(np.sign))

        for i in range(1, n_future + 1):
            window.append(self._close.diff(-i).apply(np.sign))

        window = pd.concat(window, axis=1).sum(axis=1)
        series = pd.Series(
            np.select([window == order, window == -order], [1, -1], default=np.nan),
            index=self._index, name=f'swing_window_{n_past}_{n_future}'
        )

        if not lookahead_bias:
            series = series.shift(n_future)

        series = series.fillna(0).astype(int)
        return series

    def swing_directional(self, pct: float = 0.02, lookahead_bias: bool = True) -> pd.Series:
        '''
        Labelling swing points using Directional Change (DC)

        Parameters
        ----------
        pct : float
            Percentage threshold to determine directional changes.
        lookahead_bias : bool
            If True, labels on the event date (extreme itself).
            If False, labels on the inference date (when change is confirmed).

        Returns
        -------
        series : pd.Series
            The labelling signal (+1 for top, -1 for bottom, 0 for none).
        '''
        close = self._close.to_list()

        last_bottom = True
        max_price = close[0]
        min_price = close[0]
        max_price_idx = 0
        min_price_idx = 0

        tops = []
        bottoms = []

        for i in range(len(close)):
            if last_bottom:
                if close[i] > max_price:
                    max_price = close[i]
                    max_price_idx = i
                elif close[i] < max_price * (1 - pct):
                    top = {
                        'extreme_idx': max_price_idx,
                        'inference_idx': i
                    }
                    tops.append(top)
                    last_bottom = False
                    min_price = close[i]
                    min_price_idx = i
            else:
                if close[i] < min_price:
                    min_price = close[i]
                    min_price_idx = i
                elif close[i] > min_price * (1 + pct):
                    bottom = {
                        'extreme_idx': min_price_idx,
                        'inference_idx': i
                    }
                    bottoms.append(bottom)
                    last_bottom = True
                    max_price = close[i]
                    max_price_idx = i

        marker = np.zeros(len(self._close), dtype=int)
        if lookahead_bias:
            for top in tops:
                marker[top['extreme_idx']] = 1
            for bottom in bottoms:
                marker[bottom['extreme_idx']] = -1
        else:
            for top in tops:
                marker[top['inference_idx']] = 1
            for bottom in bottoms:
                marker[bottom['inference_idx']] = -1

        series = pd.Series(marker, index=self._index, name=f'swing_directional_{pct:.4f}')
        return series

    def swing_pips(self, n_pips: int, dist_measure: int = 2) -> pd.Series:
        """
        Detect perceptually important points (PIPs) in a time series using an iterative selection method.

        Args:
            n_pips: The number of PIPs (important points) to detect in the series.
            dist_measure: Which distance metric to use for selection.
                1 = Euclidean Distance,
                2 = Perpendicular Distance,
                3 = Vertical Distance

        Returns:
            pd.Series of 0s and 1s, where 1 indicates an important point.
        """
        data = np.asarray(self._close)
        n = len(data)
        if n_pips < 2 or n <= 2:
            # Fallback: only endpoints are chosen.
            pips_x = [0, n - 1]
        else:
            pips_x = [0, n - 1]  # index positions of selected pips
            pips_y = [data[0], data[-1]]  # corresponding values

            for curr_point in range(2, min(n_pips, n)):
                md = 0.0  # max distance
                md_i = -1  # max index
                insert_index = -1
                for k in range(0, curr_point - 1):
                    left_adj = k
                    right_adj = k + 1
                    t_left = pips_x[left_adj]
                    t_right = pips_x[right_adj]
                    # Skip if adjacent points have no gap between
                    if t_right - t_left <= 1:
                        continue
                    price_diff = pips_y[right_adj] - pips_y[left_adj]
                    time_diff = t_right - t_left
                    slope = price_diff / time_diff
                    intercept = pips_y[left_adj] - slope * t_left

                    for i in range(t_left + 1, t_right):
                        if dist_measure == 1:
                            d = ((t_left - i) ** 2 + (pips_y[left_adj] - data[i]) ** 2) ** 0.5
                            d += ((t_right - i) ** 2 + (pips_y[right_adj] - data[i]) ** 2) ** 0.5
                        elif dist_measure == 2:
                            # Perpendicular distance from point to segment
                            d = abs((slope * i + intercept) - data[i]) / (slope ** 2 + 1) ** 0.5
                        else:
                            # Vertical distance
                            d = abs((slope * i + intercept) - data[i])

                        if d > md:
                            md = d
                            md_i = i
                            insert_index = right_adj
                if md_i >= 0 and insert_index >= 0:
                    pips_x.insert(insert_index, md_i)
                    pips_y.insert(insert_index, data[md_i])
                else:
                    break  # No suitable point found, avoid infinite loop

        # Create output: 1 for important points, 0 elsewhere
        imp_array = np.zeros(n, dtype=int)
        for idx in pips_x:
            imp_array[idx] = 1
        return pd.Series(imp_array, index=self._index, name=f'swing_pips_{n_pips}_{dist_measure}')
