import pandas as pd

from lab.technical.technical_analysis import TechnicalAnalysis

class IndicatorFilter:
    """Class to implement various technical indicator filters for trading strategies"""

    def __init__(self, data: pd.DataFrame, market_side: str) -> None:
        """Initialize the indicator filter with data"""

        if market_side not in ['long', 'short']:
            raise ValueError("market_side must be either 'long' or 'short'")

        self.data = data
        self.market_side = market_side
        self.index = data.index
        self.ta = TechnicalAnalysis(data)

    def rsi(self, threshold: int = 30, **kwargs) -> pd.DataFrame:
        """
        Relative Strength Index (RSI) long and short filters.

        Parameters
        ----------
        threshold : int, optional
            RSI threshold 5-50 (default 30). Inverted for short side.
        **kwargs
            period, ma_type, smoothing passed to RSI and smoothing MA.

        Returns
        -------
        pd.DataFrame
            DataFrame of RSI filter columns (oversold/overbought, breakout, crossover, etc.).
        """
        if not (5 <= threshold <= 50):
            raise ValueError("Threshold must be between 5 and 50")

        threshold = 100 - threshold if self.market_side == 'short' else threshold
        period = kwargs.get('period', 12)
        ma_type = kwargs.get('ma_type', 'SMA')
        smoothing = kwargs.get('smoothing', period // 4)

        rsi_series = self.ta.RSI(period=period, ma_type=ma_type)
        rsi_smooth = self.ta._get_ma(rsi_series, period=smoothing, ma_type=ma_type)

        if self.market_side == 'long':

            oversold = rsi_series < threshold
            oversold_smooth = oversold.rolling(window=smoothing, min_periods=1).max().astype(bool)
            oversold_breakout = oversold.shift() & (rsi_series > threshold)
            oversold_crossover = oversold_smooth & (rsi_smooth.shift() < rsi_series.shift()) & (rsi_smooth > rsi_series)

            rsi_bull = rsi_series > 50
            rsi_bull_crossover = rsi_bull & (rsi_series.shift() < 50)

            filters = pd.DataFrame({
                f'rsi_oversold': oversold.astype(int),
                f'rsi_oversold_breakout': oversold_breakout.astype(int),
                f'rsi_oversold_crossover': oversold_crossover.astype(int),
                f'rsi_bull': rsi_bull.astype(int),
                f'rsi_bull_crossover': rsi_bull_crossover.astype(int)
            })

        elif self.market_side == 'short':

            overbought = rsi_series > threshold
            overbought_smooth = overbought.rolling(window=smoothing, min_periods=1).max().astype(bool)
            overbought_breakout = overbought.shift() & (rsi_series < threshold)
            overbought_crossover = overbought_smooth & (rsi_smooth.shift() > rsi_series.shift()) & (rsi_smooth < rsi_series)

            rsi_bear = rsi_series < 50
            rsi_bear_crossover = rsi_bear & (rsi_series.shift() > 50)

            filters = pd.DataFrame({
                f'rsi_overbought': overbought.astype(int),
                f'rsi_overbought_breakout': overbought_breakout.astype(int),
                f'rsi_overbought_crossover': overbought_crossover.astype(int),
                f'rsi_bear': rsi_bear.astype(int),
                f'rsi_bear_crossover': rsi_bear_crossover.astype(int)
            })

        filters.columns = [col + f'_{threshold}_{period}' for col in filters.columns]
        return filters

    def macd(self, threshold: float = 0.01, **kwargs) -> pd.DataFrame:
        """
        Moving Average Convergence Divergence (MACD) long and short filters.

        Parameters
        ----------
        threshold : float, optional
            MACD line threshold 0.00-0.05 (default 0.01).
        **kwargs
            period_fast, period_slow, period_signal, ma_type for MACD.

        Returns
        -------
        pd.DataFrame
            DataFrame of MACD filter columns (bull/bear, hist, threshold, crossover).
        """
        if not (0.00 <= threshold <= 0.05):
            raise ValueError("Threshold must be between 0.00 and 0.05")

        period_fast = kwargs.get('period_fast', 12)
        period_slow = kwargs.get('period_slow', 24)
        period_signal = kwargs.get('period_signal', 6)
        ma_type = kwargs.get('ma_type', 'SMA')

        macd_frame = self.ta.MACD(period_fast=period_fast, period_slow=period_slow, period_signal=period_signal, ma_type=ma_type)
        macd_series = macd_frame[f'MACD_{period_fast}_{period_slow}_{period_signal}']
        macd_hist = macd_frame[f'MACD_hist_{period_fast}_{period_slow}_{period_signal}']

        if self.market_side == 'long':

            macd_bull = macd_series > 0
            macd_bull_hist = macd_hist > 0
            macd_bull_threshold = macd_series > threshold
            macd_bull_crossover = macd_bull_hist & (macd_series < 0)

            filters = pd.DataFrame({
                f'macd_bull': macd_bull.astype(int),
                f'macd_bull_hist': macd_bull_hist.astype(int),
                f'macd_bull_threshold': macd_bull_threshold.astype(int),
                f'macd_bull_crossover': macd_bull_crossover.astype(int),
            })

        elif self.market_side == 'short':

            macd_bear = macd_series < 0
            macd_bear_hist = macd_hist < 0
            macd_bear_threshold = macd_series < -threshold
            macd_bear_crossover = macd_bear_hist & (macd_series > 0)

            filters = pd.DataFrame({
                f'macd_bear': macd_bear.astype(int),
                f'macd_bear_hist': macd_bear_hist.astype(int),
                f'macd_bear_threshold': macd_bear_threshold.astype(int),
                f'macd_bear_crossover': macd_bear_crossover.astype(int),
            })

        filters.columns = [col + f'_{threshold}_{period_fast}_{period_slow}_{period_signal}' for col in filters.columns]
        return filters
