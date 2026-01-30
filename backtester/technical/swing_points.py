import pandas as pd
import numpy as np
from scipy.signal import find_peaks

from backtester.technical.technical_analysis import TechnicalAnalysis

class SwingPoints:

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
            index=self._index, name=f'swing_retracement_{period}_{pct}'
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
