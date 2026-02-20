import pandas as pd

from lab.strategy.blueprint import StrategyVectBase, StrategyBase
from lab.technical.technical_analysis import TechnicalAnalysis
from lab.technical.swing_points import SwingPoints

class SwingStrategyVect(StrategyVectBase):
    """Retracement Based Swing Points strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            commission: float = 0.001,
            **kwargs
        ) -> None:
        """Initialize the SwingStrategy strategy with data and parameters."""

        self._index = data.index
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        """Initialize strategy parameters on start."""

        period = self.kwargs.get('period', 20)
        period_stop = self.kwargs.get('period_stop', 40)
        pct_entry = self.kwargs.get('pct_entry', 0.1)

        self.swing = SwingPoints(df=self.data).swing_retracement(period=period, pct=pct_entry, lookahead_bias=False)
        self.trailing_stop = self._close.rolling(window=period_stop).agg(
            'min' if self.market_side == 'long' else 'max'
        ).shift(1)

        self.long_entry = (self.swing == -1)
        self.long_exit = (self._close < self.trailing_stop)
        self.short_entry = (self.swing == 1)
        self.short_exit = (self._close > self.trailing_stop)
