from typing import Union

import pandas as pd
import numpy as np

class MovingAverage:
    """Class to calculate various types of moving averages on OHLCV data"""

    def __init__(self, df: pd.DataFrame) -> None:
        """
        Initialize with OHLCV DataFrame for column-based MA calculations.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame (e.g. with 'Close' column).
        """
        self.df = df
        self.ma_types = [
            'SMA', 'EMA', 'WMA', 'HMA', 'DEMA', 'TEMA', 'TRIMA', 'ZLEMA', 'RMA',
            'FRAMA', 'SINWMA', 'SWMA', 'SSF', 'ALMA', 'KAMA', 'VAMA', 'VWMA', 'NWMA'
        ]

    def SMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Simple Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        return series.rolling(period).mean()

    def EMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Exponential Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        return series.ewm(span=period, adjust=False).mean()

    def WMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Weighted Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        weights = np.arange(1, period + 1)
        return series.rolling(period).apply(lambda x: np.dot(x, weights)/weights.sum(), raw=True)

    def HMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Hull Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        half_period = int(period/2)
        sqrt_period = int(np.sqrt(period))
        return self.WMA(2*self.WMA(series, half_period) - self.WMA(series, period), sqrt_period)

    def DEMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Double Exponential Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        return 2*self.EMA(series, period) - self.EMA(self.EMA(series, period), period)

    def TEMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Triple Exponential Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        return 3*self.EMA(series, period) - 3*self.EMA(self.EMA(series, period), period) + self.EMA(self.EMA(self.EMA(series, period), period), period)

    def TRIMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Triangular Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        half_period = int(period/2)
        return self.SMA(self.SMA(series, half_period), half_period)

    def ZLEMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Zero Lag Exponential Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        return self.EMA((series + series.diff()), period)

    def RMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Regularized Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        return series.ewm(alpha=1/period, adjust=True).mean()

    def FRAMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Fractal Adaptive Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        window = period * 2

        hh = series.rolling(period).max()
        ll = series.rolling(period).min()
        hh2 = series.rolling(window).max()
        ll2 = series.rolling(window).min()

        n1 = (hh - ll) / period
        n2 = n1.shift(period)
        n3 = (hh2 - ll2) / window

        D = (np.log(n1 + n2) - np.log(n3)) / np.log(2)
        alp = np.clip(np.exp(-4.6 * (D - 1)), .01, 1).values

        filtered = np.empty_like(series.values)
        filtered[:window] = series.values[:window]

        for i in range(window, len(series)):
            cl = series.values[i]
            filtered[i] = cl * alp[i] + (1 - alp[i]) * filtered[i - 1]

        return pd.Series(filtered, index=series.index)

    def SINWMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Sine Weighted Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        weights = np.sin(np.arange(1, period+1) * np.pi / period)
        return series.rolling(period).apply(lambda x: np.dot(x, weights)/weights.sum(), raw=True)

    def SWMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Symmetric Weighted Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        if period % 2 == 0:
            weights = np.arange(1, (period // 2) + 1)
            weights = np.concatenate([weights, weights[::-1]])
        else:
            weights = np.arange(1, (period // 2) + 1)
            weights = np.concatenate([weights, np.array([(period // 2) + 1]), weights[::-1]])

        return series.rolling(window=period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)

    def SSF(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Ehler's Super Smoother Filter

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        a0 = np.exp(-(np.pi * np.sqrt(2) / period))
        a1 = -a0 * a0
        b1 = 2 * a0 * np.cos(np.pi * np.sqrt(2) / period)
        c1 = 1 - a1 - b1
        return (c1 * series) + (b1 * series.shift(1).bfill()) + (a1 * series.shift(2).bfill())

    def ALMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10, sigma: int = 10, offset: float = 0.85) -> pd.Series:
        '''
        Arnaud Legoux Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.
        sigma : int
            The sigma of the moving average.
        offset : float
            The offset of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        m = offset * (period-1)
        s = period/sigma
        wtd = np.array([np.exp(-0.5 * (i-m)**2 / s**2) for i in range(period)])
        def weighted_average(window):
            return np.dot(window, wtd) / wtd.sum()

        return series.rolling(window=period, min_periods=period).apply(weighted_average, raw=True)

    def KAMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10, fast: int = 10, slow: int = 20) -> pd.Series:
        '''
        Kaufman's Adaptive Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.
        sigma : int
            The sigma of the moving average.
        offset : float
            The offset of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = arr.copy()
        er = series.diff(period) / series.diff(period).abs().rolling(period).sum()
        fast_alpha, slow_alpha = 2/(fast+1), 2/(slow+1)
        sc = (er * (fast_alpha - slow_alpha) + slow_alpha) ** 2
        sma = self.SMA(series, period)
        kama = []
        for s, ma, price in zip(sc.items(), sma.shift().items(), series.items()):
            if len(kama) > 0 and not pd.isna(kama[-1]) and not pd.isna(ma[1]) and not pd.isna(s[1]) and not pd.isna(price[1]):
                kama.append(kama[-1] + s[1] * (price[1] - kama[-1]))
            else:
                if not pd.isna(ma[1]) and not pd.isna(s[1]) and not pd.isna(price[1]):
                    kama.append(ma[1] + s[1] * (price[1] - ma[1]))
                else:
                    kama.append(np.nan)
        return pd.Series(kama, index=series.index)

    def VAMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Volume Adjusted Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        vp = self.df['Volume'] * arr
        vol_avg = self.df['Volume'].rolling(window=period).mean()
        vol_ratio = pd.Series(vp / vol_avg, name='VAMA')
        cum_sum = (vol_ratio * arr).rolling(window=period).sum()
        cum_div = vol_ratio.rolling(window=period).sum()
        series = cum_sum / cum_div
        series = series.astype('float')
        series.name = 'VAMA'
        return series

    def VWMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 10) -> pd.Series:
        '''
        Volume Weighted Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        series = (self.df['Volume'] * arr).rolling(period).mean() / self.df['Volume'].rolling(period).mean()
        series = series.astype('float')
        series.name = 'VWMA'
        return series

    def NWMA(self, arr: Union[str, pd.Series] = 'Close', period: int = 100, bandwidth: int = 5) -> pd.Series:
        '''
        Nadaraya-Watson Moving Average

        Parameters
        ----------
        arr : Union[str, pd.Series]
            The input array to calculate the moving average.
        period : int
            The period of the moving average.
        bandwidth : int
            The bandwidth of the moving average.

        Returns
        -------
        series : pd.Series
            The moving average of the input array.
        '''
        if isinstance(arr, str):
            arr = self.df[arr]
        weights = pd.Series(np.arange(period)[::-1]).apply(
            lambda x: (1 / (np.sqrt(2 * np.pi) * bandwidth)) * np.exp(-0.5 * ((x / bandwidth) ** 2))
            )
        weights = weights / weights.sum()

        series = arr.copy()
        series = series.rolling(period).apply(lambda x: np.dot(x, weights), raw=True)
        series = series.astype('float')
        series.name = 'NMA'
        return series
