import pandas as pd

from backtester.technical import TechnicalAnalysis, IndicatorFilter, SwingPoints


class StrategyML:

    def __init__(self, df: pd.DataFrame, market_side: str) -> None:
        """Initialize the StrategyML class with data and market side."""
        if market_side not in ['long', 'short']:
            raise ValueError("market_side must be either 'long' or 'short'")

        self.df = df
        self.market_side = market_side

        self.ta = TechnicalAnalysis(df)
        self.ind_filter = IndicatorFilter(df, market_side)
        self.swing = SwingPoints(df)

    def get_target(self, method: str, **kwargs) -> pd.Series:
        """Get target series based on the specified method."""
        y = getattr(self.swing, method)(**kwargs)
        y = y.replace(-1, 0) if self.market_side == 'long' else y
        y = y.replace(1, 0) if self.market_side == 'short' else y
        return y

    def get_features(self) -> pd.DataFrame:

        X = []

        X.append(self.ind_filter.rsi(threshold=30, period=24))
        X.append(self.ind_filter.rsi(threshold=25, period=12))
        X.append(self.ind_filter.rsi(threshold=20, period=6))

        X.append(self.ind_filter.macd(threshold=0.0150, period=24, slow_period=48, signal_period=12))
        X.append(self.ind_filter.macd(threshold=0.0125, period=12, slow_period=24, signal_period=6))
        X.append(self.ind_filter.macd(threshold=0.0100, period=6, slow_period=12, signal_period=3))

        return pd.concat(X, axis=1)


