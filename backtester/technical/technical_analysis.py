import pandas as pd
import numpy as np

from backtester.technical.moving_average import MovingAverage
from backtester.technical.candlestick_patterns import CandlePatterns

class TechnicalAnalysis:
    """Class to perform technical analysis on OHLCV data"""

    def __init__(self, df: pd.DataFrame):
        """Initialize the technical analysis with OHLCV data, moving averages, and candlestick patterns"""

        self._index = df.index
        self._open = df['Open']
        self._high = df['High']
        self._low = df['Low']
        self._close = df['Close']
        self._volume = df['Volume']

        self.ma = MovingAverage(df)
        self.cdl = CandlePatterns(df)

    def _get_ma(self, series: pd.Series, period: int, ma_type: str, **kwargs) -> pd.Series:
        """Get the moving average for a given period and type."""
        return getattr(self.ma, ma_type)(series, period, **kwargs)

    def _get_cdl(self, pattern: str, **kwargs) -> pd.Series:
        """Get the candlestick pattern for a given type."""
        return getattr(self.cdl, pattern)(**kwargs)

    def RSI(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Relative Strength Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The relative strength index.
        '''
        delta = self._close.diff()
        up, down = delta.copy(), delta.copy()
        up.loc[up < 0] = 0
        down.loc[down > 0] = 0

        gain = self._get_ma(up, period, ma_type)
        loss = self._get_ma(down.abs(), period, ma_type)
        rs = gain / loss

        series = 100 - (100 / (1 + rs))
        series = series.astype('float')
        series.name = f'RSI_{period}'
        return series

    def RSILAGUERRE(self, period: int = 10, gamma: float = 0.5, ma_type: str = 'SMA'):
        '''
        Laguerre Relative Strength Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        gamma : float
            The gamma value.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The laguerre relative strength index.
        '''
        L0 = self._get_ma(self._close, int(period*gamma), ma_type)
        L1 = self._get_ma(self._close, period, ma_type)
        L2 = L1.shift(1)
        L3 = L1.shift(2)

        cu = ((L0 >= L1) * (L0 - L1)) + ((L1 >= L2) * (L1 - L2)) + ((L2 >= L3) * (L2 - L3))
        cd = ((L0 < L1) * (L1 - L0)) + ((L1 < L2) * (L2 - L1)) + ((L2 < L3) * (L3 - L2))

        series = cu / (cu + cd)
        series = series.astype('float')
        series.name = f'RSILAGUERRE_{period}'
        return series

    def STOCH(self, period: int = 10, period_signal: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Stochastic Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.
        period_signal : int
            The period of the signal moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The stochastic oscillator.
        '''
        lowest_low = self._close.rolling(period).min()
        highest_high = self._close.rolling(period).max()

        stoch = 100 * (self._close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
        stoch_ma = self._get_ma(stoch, period_signal, ma_type)
        stoch_diff = stoch - stoch_ma

        dataframe = pd.concat([stoch, stoch_ma, stoch_diff], axis=1)
        dataframe.columns = [f'STOCH_{period}_{period_signal}', f'STOCH_ma_{period}_{period_signal}', f'STOCH_diff_{period}_{period_signal}']
        dataframe = dataframe.astype('float')
        return dataframe

    def STOCHRSI(self, period: int = 10, period_signal: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Stochastic RSI

        Parameters
        ----------
        period : int
            The period of the moving average.
        period_signal : int
            The period of the signal moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The stochastic rsi.
        '''
        rsi = self.RSI(period, ma_type)
        lowest_low = rsi.rolling(period).min()
        highest_high = rsi.rolling(period).max()

        stoch_rsi = 100 * (rsi - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
        stoch_rsi_ma = self._get_ma(stoch_rsi, period_signal, ma_type)
        stoch_rsi_diff = stoch_rsi - stoch_rsi_ma

        dataframe = pd.concat([stoch_rsi, stoch_rsi_ma, stoch_rsi_diff], axis=1)
        dataframe.columns = [f'STOCHRSI_{period}_{period_signal}', f'STOCHRSI_ma_{period}_{period_signal}', f'STOCHRSI_diff_{period}_{period_signal}']
        dataframe = dataframe.astype('float')
        return dataframe

    def MACD(self, period_fast : int = 10, period_slow: int = 20, period_signal: int = 10, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Moving Average Convergence Divergence

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        period_signal : int
            The period of the signal moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The moving average convergence divergence.
        '''
        ma_fast = self._get_ma(self._close, period_fast, ma_type)
        ma_slow = self._get_ma(self._close, period_slow, ma_type)
        macd = (ma_fast / ma_slow) - 1
        macd_signal = self._get_ma(macd, period_signal, ma_type)
        macd_hist = macd - macd_signal
        dataframe = pd.concat([macd, macd_signal, macd_hist], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'MACD_{period_fast}_{period_slow}_{period_signal}', f'MACD_signal_{period_fast}_{period_slow}_{period_signal}', f'MACD_hist_{period_fast}_{period_slow}_{period_signal}']
        return dataframe

    def WILLR(self, period: int = 10) -> pd.DataFrame:
        '''
        Williams %R

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        dataframe : pd.DataFrame
            The williams %R.
        '''
        highest_high = self._close.rolling(period).max()
        lowest_low = self._close.rolling(period).min()
        willr_high = 100 * (highest_high - self._close) / (highest_high - lowest_low).replace(0, np.nan)
        willr_low = 100 * (self._close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
        willr_osc = willr_low - willr_high
        dataframe = pd.concat([willr_high, willr_low, willr_osc], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'WILLR_high_{period}', f'WILLR_low_{period}', f'WILLR_osc_{period}']
        return dataframe

    def SLOPE(self, period: int = 10, normalize: bool = False) -> pd.Series:
        '''
        Linear Regression Slope

        Parameters
        ----------
        period : int
            The period of the moving average.
        normalize : bool
            If True, the slope will be normalized.

        Returns
        -------
        series : pd.Series
            The linear regression slope.
        '''
        x = np.arange(1, period + 1)
        x_sum = 0.5 * period * (period + 1)
        x2_sum = x_sum * (2 * period + 1) / 3
        divisor = period * x2_sum - x_sum * x_sum

        def lr_slope(series: pd.Series) -> float:
            y_sum = series.sum()
            xy_sum = (x * series).sum()

            slope = (period * xy_sum - x_sum * y_sum) / divisor
            return slope

        series = self._close.rolling(window=period).apply(lr_slope, raw=True)
        if normalize:
            series = 100 * series / self._close.diff(period).abs().rolling(window=period).sum()
        series = series.astype('float')
        series.name = f'SLOPE_{period}'
        return series

    def ER(self, period: int = 10) -> pd.Series:
        '''
        Kaufman Efficiency Ratio

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The kaufman efficiency ratio.
        '''
        series = self._close.diff(period) / self._close.diff().abs().rolling(window=period).sum()
        series = series.astype('float')
        series.name = f'ER_{period}'
        return series

    def CMO(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Chande Momentum Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The chande momentum oscillator.
        '''
        arr_diff = self._close.diff()
        diff_up, diff_down = arr_diff.copy(), arr_diff.copy()
        diff_up[diff_up < 0] = 0
        diff_down[diff_down > 0] = 0

        gain = self._get_ma(diff_up, period, ma_type)
        loss = self._get_ma(diff_down.abs(), period, ma_type)

        series = 100 * ((gain - loss) / (gain + loss))
        series = series.astype('float')
        series.name = f'CMO_{period}'
        return series

    def TSI(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        True Strength Index

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The true strength index.
        '''
        arr_diff = self._close.diff()
        ma_1 = self._get_ma(arr_diff, period_slow, ma_type)
        ma_2 = self._get_ma(ma_1, period_fast, ma_type)

        abs_diff = arr_diff.abs()
        abs_ma_1 = self._get_ma(abs_diff, period_slow, ma_type)
        abs_ma_2 = self._get_ma(abs_ma_1, period_fast, ma_type)

        series = 100 * ma_2 / abs_ma_2
        series = series.astype('float')
        series.name = f'TSI_{period_fast}_{period_slow}'
        return series

    def TDSEQ(self) -> pd.DataFrame:
        '''
        Tom Demark Sequential

        Returns
        -------
        dataframe : pd.DataFrame
            The tom demark sequential.
        '''
        def true_sequence_count(series: pd.Series) -> int:
            index = series.where(series == False).last_valid_index()
            if index is None:
                return series.count()
            else:
                s = series[series.index > index]
                return s.count()

        def calc_td(series: pd.Series, direction: str) -> pd.Series:
            td_bool = series.diff(5) > 0 if direction == 'up' else series.diff(5) < 0
            td_num = pd.Series(np.where(td_bool, td_bool.rolling(10, min_periods=0).apply(true_sequence_count), 0))
            td_num = td_num.mask(td_num == 0)
            return td_num

        up_seq = calc_td(self._close, 'up').fillna(0).astype(int)
        down_seq = calc_td(self._close, 'down').fillna(0).astype(int)
        seq_osc = up_seq - down_seq

        dataframe = pd.concat([up_seq, down_seq, seq_osc], axis=1)
        dataframe.index = self._index
        dataframe = dataframe.astype('int')
        dataframe.columns = [f'TDSEQ_up', 'TDSEQ_down', 'TDSEQ_osc']
        return dataframe

    def STC(self, period_fast : int = 10, period_slow: int = 20, period_signal : int = 10, period_k: int = 10, period_d: int = 5, ma_type: str = 'SMA') -> pd.Series:
        '''
        Schaff Trend Cycle

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        period_signal : int
            The period of the signal moving average.
        period_k : int
            The period of the %K.
        period_d : int
            The period of the %D.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The schaff trend cycle.
        '''
        macd = self.MACD(period_fast, period_slow, period_signal, ma_type).iloc[:,0]
        stok = 100 * ((macd - macd.rolling(period_k).min()) / (macd.rolling(period_k).max() - macd.rolling(period_k).min()))
        stod = self._get_ma(stok, period_d, ma_type)
        series = self._get_ma(stod, period_d, ma_type)
        series = series.astype('float')
        series.name = f'STC_{period_fast}_{period_slow}_{period_signal}_{period_k}_{period_d}'
        return series

    def SMI(self, period: int = 10, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        SMI Ergodic Indicator

        Parameters
        ----------
        period : int
            The period of the moving average.
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The smi ergodic indicator.
        '''
        tsi = self.TSI(period_fast, period_slow, ma_type)
        series = tsi - self._get_ma(tsi, period, ma_type)
        series = series.astype('float')
        series.name = f'SMI_{period}_{period_fast}_{period_slow}'
        return series

    def ROC(self, period: int = 10) -> pd.Series:
        '''
        Rate of Change

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The rate of change.
        '''
        mom = self._close.diff(period)
        series = 100 * (mom / self._close.shift(period))
        series = series.astype('float')
        series.name = f'ROC_{period}'
        return series

    def COPC(self, period: int = 10, period_fast : int = 10, period_slow: int = 20) -> pd.Series:
        '''
        Coppock Curve

        Parameters
        ----------
        period : int
            The period of the moving average.
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.

        Returns
        -------
        series : pd.Series
            The coppock curve.
        '''
        total_roc = self.ROC(period_fast) + self.ROC(period_slow)
        series = self.ma.WMA(total_roc, period)
        series = series.astype('float')
        series.name = f'COPC_{period}_{period_fast}_{period_slow}'
        return series

    def PSL(self, period: int = 10) -> pd.DataFrame:
        '''
        Psychological Line

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        dataframe : pd.DataFrame
            The psychological line.
        '''
        diff = self._close.diff().apply(np.sign).fillna(0)
        diff_bull, diff_bear = diff.copy(), diff.copy()
        diff_bull[diff_bull < 0] = 0
        diff_bear[diff_bear > 0] = 0

        psl_bull = (100 * diff_bull.rolling(period).sum()) / period
        psl_bear = (100 * diff_bear.rolling(period).sum().abs()) / period
        psl_osc = psl_bull - psl_bear

        dataframe = pd.concat([psl_bull, psl_bear, psl_osc], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'PSL_bull_{period}', f'PSL_bear_{period}', f'PSL_osc_{period}']
        return dataframe

    def INERTIA(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Inertia

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The inertia.
        '''
        x = np.arange(1, period + 1)
        x_sum = 0.5 * period * (period + 1)
        x2_sum = x_sum * (2 * period + 1) / 3
        divisor = period * x2_sum - x_sum * x_sum

        def lr_slope(series: pd.Series) -> float:
            y_sum = series.sum()
            xy_sum = (x * series).sum()

            slope = (period * xy_sum - x_sum * y_sum) / divisor
            return slope

        rvi = self.RVI(period, ma_type)
        series = rvi.rolling(period).apply(lr_slope)
        series = series.astype('float')
        series.name = f'INERTIA_{period}'
        return series

    def CG(self, period: int = 10) -> pd.Series:
        '''
        Center of Gravity

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The center of gravity.
        '''
        weights = np.array([period - i for i in range(0, period)])
        gravity = self._close.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)
        series = 100 * (gravity / self._close.rolling(period).sum())
        series = series.astype('float')
        series.name = f'CG_{period}'
        return series

    def CFO(self, period: int = 10) -> pd.Series:
        '''
        Chande Forecast Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The chande forecast oscillator.
        '''
        x = np.arange(1, period + 1)
        x_sum = 0.5 * period * (period + 1)
        x2_sum = x_sum * (2 * period + 1) / 3
        divisor = period * x2_sum - x_sum * x_sum

        def lr_forecast(series: pd.Series) -> float:
            y_sum = series.sum()
            xy_sum = (x * series).sum()

            slope = (period * xy_sum - x_sum * y_sum) / divisor
            intercept = (y_sum * x2_sum - x_sum * xy_sum) / divisor
            return slope * period + intercept

        series = (self._close / self._close.rolling(period).apply(lr_forecast, raw=True)) - 1
        series = series.astype('float')
        series.name = f'CFO_{period}'
        return series

    def BIAS(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series | pd.DataFrame:
        '''
        Bias

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series | pd.DataFrame
            The bias indicator.
        '''
        if ma_type == 'ALL':
            ma_functions = [func for func in dir(self.ma) if callable(getattr(self.ma, func)) and not func.startswith("__")]
            bias_mas = []
            for ma_type in ma_functions:
                bias_ma = self._get_ma(self._close, period, ma_type)
                series = (self._close / bias_ma) - 1
                series = series.astype('float')
                series.name = f'BIAS_{ma_type}_{period}'
                bias_mas.append(series)

            dataframe = pd.concat(bias_mas, axis=1)
            return dataframe

        else:
            bias_ma = self._get_ma(self._close, period, ma_type)
            series = (self._close / bias_ma) - 1
            series = series.astype('float')
            series.name = f'BIAS_{period}'
            return series

    def RVI(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Relative Volatility Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The relative volatility index.
        '''
        std = self._close.rolling(window=period).std()
        std_diff = std.diff().fillna(0)
        pos, neg = std_diff.copy(), std_diff.copy()

        pos[pos <= 0] = 0
        pos[pos > 0] = 1
        neg[neg >= 0] = 0
        neg[neg < 0] = 1

        pos_std_avg = self._get_ma(pos * std, period, ma_type)
        neg_std_avg = self._get_ma(neg * std, period, ma_type)

        series = (100 * pos_std_avg) / (pos_std_avg + neg_std_avg)
        series = series.astype('float')
        series.name = f'RVI_{period}'
        return series

    def SQUEEZE(self, period_bb: int = 20, period_kc: int = 20, period_mom: int = 5, scalar_bb: float = 2.0, scalar_kc: float = 2.0, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Squeeze Momentum

        Parameters
        ----------
        period_bb : int
            The period of the bollinger band.
        period_kc : int
            The period of the keltner channel.
        period_mom : int
            The period of the momentum.
        scalar_bb : float
            The scalar of the bollinger band.
        scalar_kc : float
            The scalar of the keltner channel.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The squeeze momentum.
        '''
        bbd = self.BBAND(period=period_bb, scalar=scalar_bb, ma_type=ma_type)
        kch = self.KCHANNEL(period=period_kc, scalar=scalar_kc, ma_type=ma_type)

        mom = self._close.diff(period_mom)
        squeeze = mom / self._get_ma(mom, period_mom*2, ma_type)
        squeeze_on = (bbd[f'BBAND_lower_{period_bb}_{scalar_bb}'] > kch[f'KCHANNEL_lower_{period_kc}_{scalar_kc}']) & (bbd[f'BBAND_upper_{period_bb}_{scalar_bb}'] < kch[f'KCHANNEL_upper_{period_kc}_{scalar_kc}'])

        squeeze = squeeze.astype('float')
        squeeze_on = squeeze_on.astype('int')

        squeeze.name = f'SQUEEZE_{period_bb}_{period_kc}_{period_mom}_{scalar_bb}_{scalar_kc}'
        squeeze_on.name = f'SQUEEZE_ON_{period_bb}_{period_kc}_{period_mom}_{scalar_bb}_{scalar_kc}'

        dataframe = pd.concat([squeeze, squeeze_on], axis=1)
        return dataframe

    def BBAND(self, period: int = 10, scalar: float = 2.0, normalize: bool = False, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Bollinger Band

        Parameters
        ----------
        period : int
            The period of the moving average.
        scalar : float
            The scalar of the bollinger band.
        normalize : bool
            If True, the bollinger band will be normalized.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The bollinger band.
        '''
        std = self._close.rolling(window=period).std()
        middle = self._get_ma(self._close, period, ma_type)
        upper = middle + (scalar * std)
        lower = middle - (scalar * std)
        bb_range = upper - lower
        dataframe = pd.concat([upper, lower, bb_range], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'BBAND_upper_{period}_{scalar}', f'BBAND_lower_{period}_{scalar}', f'BBAND_range_{period}_{scalar}']
        if normalize:
            dataframe[f'BBAND_range_{period}_{scalar}'] = dataframe[f'BBAND_upper_{period}_{scalar}'] / dataframe[f'BBAND_lower_{period}_{scalar}']
            dataframe[f'BBAND_upper_{period}_{scalar}'] = dataframe[f'BBAND_upper_{period}_{scalar}'] / self._close
            dataframe[f'BBAND_lower_{period}_{scalar}'] = dataframe[f'BBAND_lower_{period}_{scalar}'] / self._close
        return dataframe

    def KCHANNEL(self, period: int = 10, scalar: float = 2.0, normalize: bool = False, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Keltner Channel

        Parameters
        ----------
        period : int
            The period of the moving average.
        scalar : float
            The scalar of the bollinger band.
        normalize : bool
            If True, the bollinger band will be normalized.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The keltner channel.
        '''
        avg_close_range = self._get_ma(self._close.diff().fillna(0).abs(), period, ma_type)
        middle = self._get_ma(self._close, period, ma_type)
        upper = middle + (scalar * avg_close_range)
        lower = middle - (scalar * avg_close_range)
        kc_range = upper - lower
        dataframe = pd.concat([upper, lower, kc_range], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'KCHANNEL_upper_{period}_{scalar}', f'KCHANNEL_lower_{period}_{scalar}', f'KCHANNEL_range_{period}_{scalar}']
        if normalize:
            dataframe[f'KCHANNEL_range_{period}_{scalar}'] = dataframe[f'KCHANNEL_upper_{period}_{scalar}'] / dataframe[f'KCHANNEL_lower_{period}_{scalar}']
            dataframe[f'KCHANNEL_upper_{period}_{scalar}'] = dataframe[f'KCHANNEL_upper_{period}_{scalar}'] / self._close
            dataframe[f'KCHANNEL_lower_{period}_{scalar}'] = dataframe[f'KCHANNEL_lower_{period}_{scalar}'] / self._close
        return dataframe

    def UI(self, period: int = 10) -> pd.Series:
        '''
        Ulcer Index

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The ulcer index.
        '''
        arr_max = self._close.rolling(window=period).max()
        arr_min = self._close.rolling(window=period).min()
        downside = 100 * ((self._close / arr_max) - 1)
        upside = 100 * ((self._close / arr_min) - 1)

        ui_down = (downside ** 2).rolling(period).mean().apply(np.sqrt)
        ui_up = (upside ** 2).rolling(period).mean().apply(np.sqrt)
        ui_osc = ui_up - ui_down

        dataframe = pd.concat([ui_down, ui_up, ui_osc], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'UI_down_{period}', f'UI_up_{period}', f'UI_osc_{period}']
        return dataframe

    def RUN(self, period: int = 10, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Long and Short Runs

        Parameters
        ----------
        period : int
            The period of the moving average.
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The long and short runs.
        '''
        close_diff_fast = self._get_ma(self._close, period_fast, ma_type).diff(period)
        close_diff_slow = self._get_ma(self._close, period_slow, ma_type).diff(period)

        increasing_fast = close_diff_fast > 0
        decreasing_fast = close_diff_fast < 0
        increasing_slow = close_diff_slow > 0
        decreasing_slow = close_diff_slow < 0

        inc_dec = increasing_fast & decreasing_slow
        inc_inc = increasing_fast & increasing_slow
        dec_inc = decreasing_fast & increasing_slow
        dec_dec = decreasing_fast & decreasing_slow

        long_run = (inc_dec | inc_inc).astype(int)
        short_run = (dec_inc | dec_dec).astype(int)

        series = long_run - short_run
        series = series.astype('int')
        series.name = f'RUN_{period}_{period_fast}_{period_slow}'
        return series

    def DPO(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Detrend Price Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The detrend price oscillator.
        '''
        t = int(0.5 * period) + 1
        series = (self._close.shift(t) / self._get_ma(self._close, period, ma_type)) - 1
        series = series.astype('float')
        series.name = f'DPO_{period}'
        return series

    def VHF(self, period: int = 10) -> pd.Series:
        '''
        Vertical Horizontal Filter

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The vertical horizontal filter.
        '''
        hcp = self._close.rolling(period).max()
        lcp = self._close.rolling(period).min()
        diff = np.fabs(self._close.diff())
        series  = np.fabs(hcp - lcp) / diff.rolling(period).sum()
        series = series.astype('float')
        series.name = f'VHF_{period}'
        return series

    def UO(self, period: int = 10) -> pd.Series:
        '''
        Ultimate Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The ultimate oscillator.
        '''
        period_fast, period_medium, period_slow = period, period*2, period*5
        tdf = pd.DataFrame({"high": self._high, "low": self._low, "close_lag": self._close.shift()})
        max_h_or_pc = tdf.loc[:, ["high", "close_lag"]].max(axis=1)
        min_l_or_pc = tdf.loc[:, ["low", "close_lag"]].min(axis=1)

        bp = self._close - min_l_or_pc
        tr = max_h_or_pc - min_l_or_pc

        fast_avg = bp.rolling(window=period_fast).sum() / tr.rolling(window=period_fast).sum()
        medium_avg = bp.rolling(window=period_medium).sum() / tr.rolling(window=period_medium).sum()
        slow_avg = bp.rolling(window=period_slow).sum() / tr.rolling(window=period_slow).sum()

        total_weight = period_fast + period_medium + period_slow
        weights = (period_fast * fast_avg) + (period_medium * medium_avg) + (period_slow * slow_avg)

        series = 100 * weights / total_weight
        series = series.astype('float')
        series.name = f'UO_{period}'
        return series

    def RVGI(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Relative Vigor Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The relative vigor index.
        '''
        high_low_range = self._high - self._low
        close_open_range = self._close - self._open

        high_low = self._get_ma(high_low_range, period, ma_type).rolling(window=period).sum()
        close_open = self._get_ma(close_open_range, period, ma_type).rolling(window=period).sum()

        series = close_open / high_low
        series = series.astype('float')
        series.name = f'RVGI_{period}'
        return series

    def PGO(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Pretty Good Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The pretty good oscillator.
        '''
        ma_osc = self._close - self._get_ma(self._close, period, ma_type)
        series = ma_osc / self.ATR(period=period, ma_type=ma_type)
        series = series.astype('float')
        series.name = f'PGO_{period}'
        return series

    def KDJ(self, period: int = 10, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        KDJ Indicator

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.DataFrame
            The kdj indicator.
        '''
        period_smooth = 2*period
        highest_high = self._high.rolling(period).max()
        lowest_low = self._low.rolling(period).min()

        fastk = 100 * (self._close - lowest_low) / (highest_high - lowest_low)

        k = self._get_ma(fastk, period_smooth, ma_type)
        d = self._get_ma(k, period_smooth, ma_type)
        j = 3 * k - 2 * d

        dataframe = pd.concat([k, d, j], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'KDJ_k_{period}', f'KDJ_d_{period}', f'KDJ_j_{period}']
        return dataframe

    def ERI(self, period: int = 10, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Elder Ray Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.DataFrame
            The elder ray index.
        '''
        ma = self._get_ma(self._close, period, ma_type)
        bull = self._high / ma
        bear = self._low / ma
        series = (bull + bear) / 2
        series.astype('float')
        series.name = f'ERI_{period}'
        return series

    def CCI(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Commodity Channel Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The commodity channel index.
        '''
        typical_price = (self._high + self._low + self._close) / 3
        ma_tp = self._get_ma(typical_price, period, ma_type)
        mad_tp = typical_price.rolling(period).apply(lambda x: np.fabs(x - x.mean()).mean(), raw=True)

        series = (typical_price - ma_tp) / (0.015 * mad_tp)
        series = series.astype('float')
        series.name = f'CCI_{period}'
        return series

    def BRAR(self, period: int = 10) -> pd.DataFrame:
        '''
        Emotion and Willingness Indicator

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.DataFrame
            The emotion and willingness indicator.
        '''
        close_high_rng = self._high - self._close
        close_low_rng = self._close - self._low
        close_shift_high_rng = self._high - self._close.shift()
        close_shift_low_rng = self._close.shift() - self._low
        close_shift_high_rng[close_shift_high_rng < 0] = 0
        close_shift_low_rng[close_shift_low_rng < 0] = 0

        ar = 100 * close_high_rng.rolling(period).sum() / close_low_rng.rolling(period).sum()
        br = 100 * close_shift_high_rng.rolling(period).sum() / close_shift_low_rng.rolling(period).sum()

        dataframe = pd.concat([ar, br], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'BRAR_ar_{period}', f'BRAR_br_{period}']
        return dataframe

    def BOP(self) -> pd.Series:
        '''
        Balance of Power

        Returns
        -------
        series : pd.Series
            The balance of power.
        '''
        high_low_rng = self._high - self._low
        open_close_rng = self._open - self._close
        series = 100 * open_close_rng / high_low_rng
        series = series.astype('float')
        series.name = 'BOP'
        return series

    def AO(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Awesome Oscillator

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The awesome oscillator.
        '''
        median_price = (self._high + self._low) / 2
        fast = self._get_ma(median_price, period_fast, ma_type)
        slow = self._get_ma(median_price, period_slow, ma_type)
        series = (fast / slow) - 1
        series = series.astype('float')
        series.name = f'AO_{period_fast}_{period_slow}'
        return series

    def VBM(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Volatility Based Momentum

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The volatility based momentum.
        '''
        series = self._close.diff(period) / self.ATR(period=period, ma_type=ma_type)
        series = series.astype('float')
        series.name = f'VBM_{period}'
        return series

    def TR(self) -> pd.Series:
        '''
        True Range

        Returns
        -------
        series : pd.Series
            The true range.
        '''
        series = pd.concat([
            self._high - self._low,
            (self._high - self._close.shift()).abs(),
            (self._low - self._close.shift()).abs()
        ], axis=1).max(axis=1)
        series = series.astype('float')
        series.name = 'TR'

        return series

    def ATR(self, period: int = 10, normalize: bool = False, ma_type: str = 'SMA') -> pd.Series:
        '''
        Average True Range

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The average true range.
        '''
        tr = self.TR()
        series = self._get_ma(tr, period, ma_type)
        if normalize:
            series = series / self._close
        series = series.astype('float')
        series.name = f'ATR_{period}'
        return series

    def ACCBAND(self, period: int = 10, scalar: float = 2.0, normalize: bool = False, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Acceleration Band

        Parameters
        ----------
        period : int
            The period of the moving average.
        scalar : float
            The scalar of the acceleration band.
        normalize : bool
            If True, the acceleration band will be normalized.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The acceleration band.
        '''
        hl_ratio = ((self._high - self._low) / (self._high + self._low)) * scalar
        lower = self._get_ma(self._low * (1 - hl_ratio), period, ma_type)
        upper = self._get_ma(self._high * (1 + hl_ratio), period, ma_type)
        acc_range = upper - lower
        dataframe = pd.concat([upper, lower, acc_range], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'ACCBAND_upper_{period}_{scalar}', f'ACCBAND_lower_{period}_{scalar}', f'ACCBAND_range_{period}_{scalar}']
        if normalize:
            dataframe[f'ACCBAND_range_{period}_{scalar}'] = dataframe[f'ACCBAND_upper_{period}_{scalar}'] / dataframe[f'ACCBAND_lower_{period}_{scalar}']
            dataframe[f'ACCBAND_upper_{period}_{scalar}'] = dataframe[f'ACCBAND_upper_{period}_{scalar}'] / self._close
            dataframe[f'ACCBAND_lower_{period}_{scalar}'] = dataframe[f'ACCBAND_lower_{period}_{scalar}'] / self._close
        return dataframe

    def DCHANNEL(self, period: int = 10, normalize: bool = False) -> pd.DataFrame:
        '''
        Donchian Channel

        Parameters
        ----------
        period : int
            The period of the moving average.
        normalize : bool
            If True, the donchian channel will be normalized.

        Returns
        -------
        dataframe : pd.DataFrame
            The donchian channel.
        '''
        upper = self._high.rolling(window=period).max()
        lower = self._low.rolling(window=period).min()
        dc_range = upper - lower
        dataframe = pd.concat([upper, lower, dc_range], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'DCHANNEL_upper_{period}', f'DCHANNEL_lower_{period}', f'DCHANNEL_range_{period}']
        if normalize:
            dataframe[f'DCHANNEL_range_{period}'] = upper / lower
            dataframe[f'DCHANNEL_upper_{period}'] = upper / self._close
            dataframe[f'DCHANNEL_lower_{period}'] = self._close / lower
        return dataframe

    def ABER(self, period: int = 10, normalize: bool = False, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Aberration

        Parameters
        ----------
        period : int
            The period of the moving average.
        normalize : bool
            If True, the aberration will be normalized.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The aberration indicator.
        '''
        atr = self.ATR(period=period, ma_type=ma_type)
        tp = (self._high + self._low + self._close) / 3

        zg = self._get_ma(tp, period, ma_type)
        sg = zg + atr
        xg = zg - atr

        dataframe = pd.concat([zg, sg, xg], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'ABER_zg_{period}', f'ABER_sg_{period}', f'ABER_xg_{period}']
        if normalize:
            dataframe = dataframe.apply(lambda x: tp / x, axis=0)
        return dataframe

    def MASSI(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Mass Index

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The mass index.
        '''
        high_low_rng = self._high - self._low
        hl_ma1 = self._get_ma(high_low_rng, period_fast, ma_type)
        hl_ma2 = self._get_ma(hl_ma1, period_fast, ma_type)
        hl_ratio = hl_ma1 / hl_ma2

        series = hl_ratio.rolling(period_slow, min_periods=period_slow).sum()
        series = series.astype('float')
        series.name = f'MASSI_{period_fast}_{period_slow}'
        return series

    def PDIST(self) -> pd.Series:
        '''
        Price Distance

        Returns
        -------
        series : pd.Series
            The price distance.
        '''
        pdist = 2 * (self._high - self._low)
        pdist = pdist + (self._open - self._close.shift()).abs() - (self._close - self._open).abs()
        series = pdist / (self._high - self._low)
        series = series.astype('float')
        series.name = 'PDIST'
        return series

    def THERMO(self, period: int = 10, long: float = 2.0, short: float = 0.5, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Elders Thermometer

        Parameters
        ----------
        period : int
            The period of the moving average.
        long : float
            The long scalar of the thermometer.
        short : float
            The short scalar of the thermometer.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The edler thermometer.
        '''
        thermoL = (self._low.shift() - self._low).abs()
        thermoH = (self._high - self._high.shift()).abs()

        thermo = np.minimum(thermoL, thermoH)
        thermo_ma = self._get_ma(thermo, period, ma_type)
        thermo_long = thermo < (thermo_ma * long)
        thermo_short = thermo > (thermo_ma * short)

        dataframe = pd.concat([thermo_long, thermo_short], axis=1)
        dataframe.columns = [f'THERMO_long_{period}_{long}_{short}', f'THERMO_short_{period}_{long}_{short}']
        dataframe = dataframe.astype('int')
        return dataframe

    def DMI(self, period: int = 10, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Directional Movement Indicator

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The directional movement indicator.
        '''
        ohlc_dmi = pd.DataFrame(index=self._index)
        ohlc_dmi['up_move'] = self._high.diff()
        ohlc_dmi['down_move'] = -self._low.diff()

        valid_up_move = (ohlc_dmi['up_move'] > 0) & (ohlc_dmi['up_move'] > ohlc_dmi['down_move'])
        valid_down_move = (ohlc_dmi['down_move'] > 0) & (ohlc_dmi['down_move'] > ohlc_dmi['up_move'])

        ohlc_dmi.loc[~valid_up_move, 'up_move'] = 0
        ohlc_dmi.loc[~valid_down_move, 'down_move'] = 0

        atr = self.ATR(period=period, ma_type=ma_type)
        ohlc_dmi['up_move'] = ohlc_dmi['up_move'] / atr
        ohlc_dmi['down_move'] = ohlc_dmi['down_move'] / atr

        di_plus = 100 * self._get_ma(ohlc_dmi['up_move'], period, ma_type)
        di_minus = 100 * self._get_ma(ohlc_dmi['down_move'], period, ma_type)
        di_osc = di_plus - di_minus

        dataframe = pd.concat([di_plus, di_minus, di_osc], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'DMI_plus_{period}', f'DMI_minus_{period}', f'DMI_osc_{period}']
        return dataframe

    def ADX(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Average Directional Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The average directional index.
        '''
        dmi = self.DMI(period, ma_type)
        dmi_diff = dmi[f'DMI_plus_{period}'] - dmi[f'DMI_minus_{period}']
        dmi_sum = dmi[f'DMI_plus_{period}'] + dmi[f'DMI_minus_{period}']
        series = 100 * (dmi_diff.abs() / dmi_sum)
        series = self._get_ma(series, period, ma_type)
        series = series.astype('float')
        series.name = f'ADX_{period}'
        return series

    def AARON(self, period: int = 10) -> pd.DataFrame:
        '''
        Aaron & Aaron Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        dataframe : pd.DataFrame
            The aaron and aaron oscillator.
        '''
        period_from_hh = self._high.rolling(period+1).apply(lambda x: int(np.argmax(x[::-1])), raw=True)
        period_from_ll = self._low.rolling(period+1).apply(lambda x: int(np.argmin(x[::-1])), raw=True)

        aaron_up , aaron_down = 100, 100
        aaron_up *= 1 - (period_from_hh / period)
        aaron_down *= 1 - (period_from_ll / period)
        aaron_osc = aaron_up - aaron_down

        dataframe = pd.concat([aaron_up, aaron_down, aaron_osc], axis=1)
        dataframe.columns = [f'AARON_up_{period}', f'AARON_down_{period}', f'AARON_osc_{period}']
        dataframe = dataframe.astype('float')
        return dataframe

    def CHOP(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Choppiness Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The choppiness index.
        '''
        hl_diff = self._high.rolling(period).max() - self._low.rolling(period).min()
        atr_sum = self.ATR(period=period, ma_type=ma_type).rolling(period).sum()

        series = 100 * (atr_sum / hl_diff) / period
        series = series.astype('float')
        series.name = f'CHOP_{period}'
        return series

    def CSKP(self, period_fast : int = 10, period_slow: int = 20, normalize: bool = False, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Chande Kroll Stop

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        normalize : bool
            If True, the chande kroll stop will be normalized.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The chande kroll stop.
        '''
        atr = self.ATR(period=period_fast, ma_type=ma_type)

        long_stop = self._high.rolling(period_fast).max() - atr
        long_stop = long_stop.rolling(period_slow).max()
        short_stop = self._low.rolling(period_fast).min() + atr
        short_stop = short_stop.rolling(period_slow).min()
        cskp_diff = long_stop - short_stop

        dataframe = pd.concat([long_stop, short_stop, cskp_diff], axis=1)
        dataframe.columns = [f'CSKP_long_{period_fast}_{period_slow}', f'CSKP_short_{period_fast}_{period_slow}', f'CSKP_diff_{period_fast}_{period_slow}']
        dataframe = dataframe.astype('float')
        if normalize:
            dataframe[f'CSKP_diff_{period_fast}_{period_slow}'] = dataframe[f'CSKP_long_{period_fast}_{period_slow}'] / dataframe[f'CSKP_short_{period_fast}_{period_slow}']
            dataframe[f'CSKP_long_{period_fast}_{period_slow}'] = dataframe[f'CSKP_long_{period_fast}_{period_slow}'] / self._close
            dataframe[f'CSKP_short_{period_fast}_{period_slow}'] = dataframe[f'CSKP_short_{period_fast}_{period_slow}'] / self._close
        return dataframe

    def QSTICK(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Qstick

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The qstick indicator.
        '''
        open_close_diff = (self._close / self._open) * 100
        series = (self._get_ma(open_close_diff, period_fast, ma_type) / self._get_ma(open_close_diff, period_slow, ma_type)) - 1
        series = series.astype('float')
        series.name = f'QSTICK_{period_fast}_{period_slow}'
        return series

    def TTMT(self, period: int = 10) -> pd.Series:
        '''
        TTM Trend

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The ttm trend.
        '''
        hl_avg = (self._high + self._low) / 2
        for i in range(1, period):
            hl_avg += (self._high.shift(i) + self._low.shift(i)) / 2
        hl_avg = hl_avg / period
        series = (self._close > hl_avg).astype(int).replace(0, -1)
        series = series.astype('int')
        series.name = f'TTMT_{period}'
        return series

    def VORTEX(self, period: int = 10) -> pd.DataFrame:
        '''
        Vortex

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        dataframe : pd.DataFrame
            The vortex indicator.
        '''
        tr = self.TR()
        tr_sum = tr.rolling(period, min_periods=period).sum()
        vmp = (self._high - self._low.shift()).abs()
        vmm = (self._low - self._high.shift()).abs()

        vip = vmp.rolling(period, min_periods=period).sum() / tr_sum
        vim = vmm.rolling(period, min_periods=period).sum() / tr_sum
        series = vip - vim
        series = series.astype('float')
        series.name = f'VORTEX_{period}'
        return series

    def FIB(self, period: int = 50, normalize: bool = False) -> pd.DataFrame:
        '''
        Fibonacci Retracement Levels

        Parameters
        ----------
        period : int
            The period of the moving average.
        normalize : bool
            If True, the fibonacci retracement levels will be normalized.

        Returns
        -------
        dataframe : pd.DataFrame
            The fibonacci retracement levels.
        '''
        high_max = self._high.rolling(period).max()
        low_min = self._low.rolling(period).min()
        diff = high_max - low_min

        levels = [0.0, 0.1, 0.2, 0.236, 0.3, 0.382, 0.4, 0.5,
                  0.6, 0.618, 0.7, 0.786, 0.8, 0.9, 1.0]
        dataframe = pd.DataFrame(index=self._index)
        for level in levels:
            dataframe[f'FIB_{period}_{level}'] = high_max - (diff * level)

        dataframe = dataframe.astype('float')
        if normalize:
            dataframe = dataframe.apply(lambda x: (x / self._close) - 1, axis=0)
        return dataframe

    def BPBP(self, period: int = 20, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Bull power and Bear power

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The bull power and bear power.
        '''
        bull_p = self._high / self._get_ma(self._close, period, ma_type)
        bear_p = self._low / self._get_ma(self._close, period, ma_type)
        dataframe = pd.concat([bull_p, bear_p], axis=1)
        dataframe.columns = [f'BPBP_bull_{period}', f'BPBP_bear_{period}']
        dataframe = dataframe.astype('float')
        return dataframe

    def BASP(self, period: int = 20, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Buying and Selling Pressure

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The buying and selling pressure.
        '''
        bp = self._high - self._close
        sp = self._close - self._low
        bp_ma = self._get_ma(bp, period, ma_type)
        sp_ma = self._get_ma(sp, period, ma_type)
        bp_div = bp / bp_ma
        sp_div = sp / sp_ma
        vol_ma = self._get_ma(self._volume, period, ma_type)
        vol_div = self._volume / vol_ma

        basp_buy = bp_div * vol_div
        basp_sell = sp_div * vol_div
        basp_osc = basp_buy - basp_sell
        dataframe = pd.concat([basp_buy, basp_sell, basp_osc], axis=1)
        dataframe.columns = [f'BASP_buy_{period}', f'BASP_sell_{period}', f'BASP_osc_{period}']
        dataframe = dataframe.astype('float')
        return dataframe

    def MFI(self, period: int = 10) -> pd.Series:
        '''
        Money Flow Index

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The money flow index.
        '''
        typical_price = (self._high + self._low + self._close) / 3
        raw_money_flow = typical_price * self._volume

        tdf = pd.DataFrame({"diff": 0, "rmf": raw_money_flow, "+mf": 0.0, "-mf": 0.0})

        tdf.loc[typical_price.diff() > 0, "diff"] = 1
        tdf.loc[tdf["diff"] == 1, "+mf"] = raw_money_flow

        tdf.loc[typical_price.diff() < 0, "diff"] = -1
        tdf.loc[tdf["diff"] == -1, "-mf"] = raw_money_flow

        psum = tdf["+mf"].rolling(period).sum()
        nsum = tdf["-mf"].rolling(period).sum()
        series = 100 * psum / (psum + nsum)
        series = series.astype('float')
        series.name = f'MFI_{period}'
        return series

    def ADOSC(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Accumulation/Distribution Oscillator

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The accumulation/distribution oscillator.
        '''
        ad = (2 * self._close - (self._high + self._low)) / (self._high - self._low)
        ad *= self._volume / self._volume.rolling(period_fast).mean()

        fast_ad = self._get_ma(ad, period_fast, ma_type)
        slow_ad = self._get_ma(ad, period_slow, ma_type)
        series = fast_ad - slow_ad
        series = series.astype('float')
        series.name = f'ADOSC_{period_fast}_{period_slow}'
        return series

    def OBVOSC(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        On Balance Volume Oscillator

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The on balance volume oscillator.
        '''
        obv = self._close.diff().apply(np.sign) * (self._volume / self._volume.rolling(period_fast).mean())
        fast_obv = self._get_ma(obv, period_fast, ma_type)
        slow_obv = self._get_ma(obv, period_slow, ma_type)
        series = fast_obv - slow_obv
        series = series.astype('float')
        series.name = f'OBVOSC_{period_fast}_{period_slow}'
        return series

    def CMF(self, period: int = 10) -> pd.Series:
        '''
        Chaikin Money Flow

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The chaikin money flow.
        '''
        ad = 2 * self._close - (self._high + self._low)
        high_low_rng = self._high - self._low
        ad *= self._volume / high_low_rng
        series = ad.rolling(period, min_periods=period).sum() / self._volume.rolling(period, min_periods=period).sum()
        series = series.astype('float')
        series.name = f'CMF_{period}'
        return series

    def EFI(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Elder's Force Index

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The elder's force index.
        '''
        price_vol_diff = self._close.pct_change() * (self._volume / self._volume.rolling(period).mean())
        series = price_vol_diff - self._get_ma(price_vol_diff, period, ma_type)
        series = series.astype('float')
        series.name = f'EFI_{period}'
        return series

    def EOM(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        Ease of Movement

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The ease of movement.
        '''
        hl_rng = self._high - self._low
        hl_ma = (self._high + self._low) / 2
        box_ratio = (self._volume / self._volume.rolling(period).mean()) / hl_rng
        eom = hl_ma.diff() / box_ratio
        series = self._get_ma(eom, period, ma_type)
        series = series.astype('float')
        series.name = f'EOM_{period}'
        return series

    def KVO(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Klinger Volume Oscillator

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The klinger volume oscillator.
        '''
        sign_vol = ((self._high + self._low + self._close) / 3).diff().apply(np.sign) * (self._volume / self._volume.rolling(period_fast).mean())
        series =  self._get_ma(sign_vol, period_fast, ma_type) - self._get_ma(sign_vol, period_slow, ma_type)
        series = series.astype('float')
        series.name = f'KVO_{period_fast}_{period_slow}'
        return series

    def VOLOSC(self, period: int = 10, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.DataFrame:
        '''
        Positive & Negative Volume Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        dataframe : pd.DataFrame
            The positive and negative volume oscillator.
        '''
        roc = self.ROC(period)
        sign_vol = self._volume.diff().apply(np.sign)
        vol_pos, vol_neg = sign_vol.copy(), sign_vol.copy()
        vol_pos[vol_pos < 0] = 0
        vol_neg[vol_neg > 0] = 0

        nvi_pos = vol_pos * roc
        nvi_neg = vol_neg.abs() * roc
        series_pos = self._get_ma(nvi_pos, period_fast, ma_type) - self._get_ma(nvi_pos, period_slow, ma_type)
        series_neg = self._get_ma(nvi_neg, period_fast, ma_type) - self._get_ma(nvi_neg, period_slow, ma_type)
        dataframe = pd.concat([series_pos, series_neg], axis=1)
        dataframe.columns = [f'VOLOSC_pos_{period}_{period_fast}_{period_slow}', f'VOLOSC_neg_{period}_{period_fast}_{period_slow}']
        dataframe = dataframe.astype('float')
        return dataframe

    def PVOLOSC(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Price-Volume Oscillator

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The price-volume oscillator.
        '''
        pvol = self._volume * self._close * self._close.diff().apply(np.sign)
        series = self._get_ma(pvol, period_fast, ma_type) - self._get_ma(pvol, period_slow, ma_type)
        series = series.astype('float')
        series.name = f'PVOLOSC_{period_fast}_{period_slow}'
        return series

    def PVR(self) -> pd.Series:
        '''
        Price Volume Rank

        Returns
        -------
        series : pd.Series
            The price volume rank.
        '''
        close_diff = self._close.diff().fillna(0)
        volume_diff = self._volume.diff().fillna(0)
        pvr = pd.Series(0, index=self._index)
        pvr.loc[(close_diff >= 0) & (volume_diff >= 0)] = 2
        pvr.loc[(close_diff >= 0) & (volume_diff < 0)]  = 1
        pvr.loc[(close_diff < 0) & (volume_diff >= 0)]  = -1
        pvr.loc[(close_diff < 0) & (volume_diff < 0)]   = -2

        series = pvr.copy()
        series = series.astype('int')
        series.name = 'PVR'
        return series

    def PVTOSC(self, period_fast : int = 10, period_slow: int = 20, ma_type: str = 'SMA') -> pd.Series:
        '''
        Price-Volume Trend Oscillator

        Parameters
        ----------
        period_fast : int
            The period of the fast moving average.
        period_slow : int
            The period of the slow moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The price-volume trend oscillator.
        '''
        pvt = self.ROC() * (self._volume / self._volume.rolling(period_fast).mean())
        series = self._get_ma(pvt, period_fast, ma_type) - self._get_ma(pvt, period_slow, ma_type)
        series = series.astype('float')
        series.name = f'PVTOSC_{period_fast}_{period_slow}'
        return series

    def ICHIMOKU(self, period_tenkan: int = 5, period_kijun: int = 20, period_senkou: int = 50, period_chikou: int = 25, normalize: bool = False) -> pd.DataFrame:
        '''
        Ichimoku Kinkō Hyō (Ichimoku)

        Parameters
        ----------
        period_tenkan : int
            The period of the tenkan-sen.
        period_kijun : int
            The period of the kijun-sen.
        period_senkou : int
            The period of the senkou span.
        period_chikou : int
            The period of the chikou span.
        normalize : bool
            If True, the ichimoku kinkō hyō will be normalized.

        Returns
        -------
        dataframe : pd.DataFrame
            The ichimoku kinkō hyō.
        '''
        tenkan_sen = (self._high.rolling(window=period_tenkan).max() + self._low.rolling(window=period_tenkan).min()) / 2
        kijun_sen = (self._high.rolling(window=period_kijun).max() + self._low.rolling(window=period_kijun).min()) / 2
        senkou_a = ((tenkan_sen + kijun_sen) / 2).shift(period_kijun)
        senkou_b = ((self._high.rolling(window=period_senkou).max() + self._low.rolling(window=period_senkou).min()) / 2).shift(period_kijun)
        chikou_sen = self._close.shift(period_chikou)
        dataframe = pd.concat([tenkan_sen, kijun_sen, senkou_a, senkou_b, chikou_sen], axis=1)
        dataframe = dataframe.astype('float')
        dataframe.columns = [f'ICHIMOKU_tenkan_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}', f'ICHIMOKU_kijun_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}', f'ICHIMOKU_senkou_a_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}', f'ICHIMOKU_senkou_b_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}', f'ICHIMOKU_chikou_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}']
        if normalize:
            dataframe_osc = dataframe.apply(lambda x: (x / self._close) - 1, axis=0)
            dataframe_osc[f'ICHIMOKU_ten_kij_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}'] = (dataframe[f'ICHIMOKU_tenkan_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}'] / dataframe[f'ICHIMOKU_kijun_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}']) - 1
            dataframe_osc[f'ICHIMOKU_senk_a_b_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}'] = (dataframe[f'ICHIMOKU_senkou_a_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}'] / dataframe[f'ICHIMOKU_senkou_b_{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}']) - 1
            dataframe = dataframe_osc.copy()
        return dataframe

    def TRIX(self, period: int = 10, ma_type: str = 'SMA') -> pd.Series:
        '''
        TRIX indicator

        Parameters
        ----------
        period : int
            The period of the moving average.
        ma_type : str
            The type of moving average to use.

        Returns
        -------
        series : pd.Series
            The trix indicator.
        '''
        mavg = self._get_ma(self._close, period, ma_type)
        series = self._get_ma(self._get_ma(mavg, period, ma_type), period, ma_type).pct_change()
        series = series.astype('float')
        series.name = f'TRIX_{period}'
        return series

    def VWAP(self, period: int = 10) -> pd.Series:
        '''
        Volume Weighted Average Price Oscillator

        Parameters
        ----------
        period : int
            The period of the moving average.

        Returns
        -------
        series : pd.Series
            The volume weighted average price oscillator.
        '''
        tp = (self._high + self._low + self._close) / 3
        series = (self._volume * tp).rolling(window=period).sum() / self._volume.rolling(window=period).sum()
        series = series.astype('float')
        series = series / self._close
        series.name = f'VWAP_{period}'
        return series

    def WCP(self) -> pd.Series:
        '''
        Weighted Closing Price Oscillator

        Returns
        -------
        series : pd.Series
            The weighted closing price oscillator.
        '''
        series = (2 * self._close + self._high + self._low) / 4
        series = series.astype('float')
        series = series / self._close
        series.name = 'WCP'
        return series

    def CONSECUTIVE(self) -> pd.Series:
        '''
        Consecutive Up/Down

        Returns
        -------
        series : pd.Series
            The consecutive up/down.
        '''
        direction = (self._open - self._close).apply(np.sign)
        consecutive_direction = direction.groupby(direction.ne(direction.shift()).cumsum()).cumcount() + 1
        consecutive_up, consecutive_down = consecutive_direction.copy(), consecutive_direction.copy()
        consecutive_up[direction <= 0] = 0
        consecutive_down[direction >= 0] = 0

        series = consecutive_down - consecutive_up
        series.name = 'CONSECUTIVE'
        return series

    def NW_ENVELOPE(self, period: int = 100, bandwidth: int = 10, pct: float = 0.05):
        '''
        Nadaraya-Watson Envelope

        Parameters
        ----------
        period : int
            The period of the moving average.
        bandwidth : int
            The bandwidth of the envelope.
        pct : float
            The percentage of the envelope.

        Returns
        -------
        dataframe : pd.DataFrame
            The nadaraya-watson envelope.
        '''
        nw_ma = self.ma.NWMA(arr=self._close, period=period, bandwidth=bandwidth)
        nw_upper = nw_ma * (1 + pct)
        nw_lower = nw_ma * (1 - pct)

        dataframe = pd.concat([nw_ma, nw_upper, nw_lower], axis=1)
        dataframe.columns = [f'NW_MA_{period}_{bandwidth}_{pct}', f'NW_UPPER_{period}_{bandwidth}_{pct}', f'NW_LOWER_{period}_{bandwidth}_{pct}']
        dataframe = dataframe.astype('float')
        return dataframe

    def RETURN(self, period: int = 1, log: bool = False) -> pd.Series:
        '''
        Return

        Parameters
        ----------
        period : int
            The period of the return.
        log : bool
            If True, the return will be log.

        Returns
        -------
        series : pd.Series
            The return.
        '''
        series = self._close.pct_change(period)
        series = series.astype('float')
        series.name = f'RETURN_{period}'
        if log:
            series = np.log(1 + series)
            series.name = f'RETURN_LOG_{period}'
        return series

    def CUMRETURN(self, period: int = 5, log: bool = False) -> pd.Series:
        '''
        Cumulative Return

        Parameters
        ----------
        period : int
            The period of the cumulative return.
        log : bool
            If True, the cumulative return will be log.

        Returns
        -------
        series : pd.Series
            The cumulative return.
        '''
        series = (self._close.pct_change() + 1).rolling(period).apply(lambda x: x.prod()) - 1
        series = series.astype('float')
        series.name = f'CUMRETURN_{period}'
        if log:
            series = np.log(1 + series)
            series.name = f'CUMRETURN_LOG_{period}'
        return series

    def CDL_PATTERN(self, cdl_patterns: str | list[str] = 'all', concatenate: bool = False) -> pd.DataFrame:
        '''
        Candlestick Patterns

        Parameters
        ----------
        cdl_type : str
            The type of candlestick pattern.
        concatenate : bool
            If True, the candlestick patterns will be concatenated.

        Returns
        -------
        dataframe : pd.DataFrame
            The candlestick patterns.
        '''

        if isinstance(cdl_patterns, str):
            if cdl_patterns.lower() == 'all':
                name = 'CDL_PATTERNS'
                patterns = self.cdl.cdl_patterns
            else:
                patterns = [cdl_patterns]

        elif isinstance(cdl_patterns, list):
            name = ','.join(cdl_patterns)
            patterns = cdl_patterns

        patterns = pd.concat([self._get_cdl(cdl_pattern) for cdl_pattern in patterns], axis=1)

        if patterns.shape[1] > 1 and concatenate:
            series = patterns.replace('', np.nan).apply(lambda row: ','.join(row.dropna().astype(str)), axis=1)
            series.name = name
            series = series.astype('category')
            return series
        else:
            dataframe = patterns.replace('', np.nan)
            dataframe = dataframe.astype('category')
            return dataframe
