import pandas as pd

from backtester.technical import TechnicalAnalysis, SwingPoints
from backtester.strategy.blueprint import StrategyVectBase, StrategyBase

class MomentumPctAtr(StrategyVectBase):
    """Momentum Percentage ATR strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            commission: float = 0.001,
            **kwargs
        ) -> None:
        """Initialize the MomentumPctAtr strategy with data and parameters."""

        self._index = data.index
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        """Initialize strategy parameters on start."""

        period_fast = self.kwargs.get('period_fast', 48)
        period_slow = self.kwargs.get('period_slow', 240)
        threshold_fast = self.kwargs.get('threshold_fast', 0.02)
        threshold_slow = self.kwargs.get('threshold_slow', 0.04)
        threshold_atr = self.kwargs.get('threshold_atr', 1.0)

        ta = TechnicalAnalysis(self.data)

        if (period_fast >= period_slow) or (threshold_fast >= threshold_slow) or (threshold_atr < 1.0):
            self.long_entry = pd.Series(False, index=self._index)
            self.long_exit = pd.Series(False, index=self._index)
            self.short_entry = pd.Series(False, index=self._index)
            self.short_exit = pd.Series(False, index=self._index)
            return

        pct_fast = ta.RETURN(period=period_fast)
        atr_fast = ta.ATR(period=period_fast)
        pct_slow = ta.RETURN(period=period_slow)
        atr_slow = ta.ATR(period=period_slow)

        self.long_entry = (pct_fast > threshold_fast) & (pct_slow > threshold_slow) & ((atr_fast / atr_slow) > threshold_atr)
        self.long_exit = (pct_fast < threshold_fast) & (pct_slow < threshold_slow) & ((atr_fast / atr_slow) < threshold_atr)
        self.short_entry = (pct_fast < -threshold_fast) & (pct_slow < -threshold_slow) & ((atr_fast / atr_slow) > threshold_atr)
        self.short_exit = (pct_fast > -threshold_fast) & (pct_slow > -threshold_slow) & ((atr_fast / atr_slow) < threshold_atr)

class MomentumPctAdx(StrategyVectBase):
    """Momentum Percentage ADX strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            commission: float = 0.001,
            **kwargs
        ) -> None:
        """Initialize the MomentumPctAtr strategy with data and parameters."""

        self._index = data.index
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        """Initialize strategy parameters on start."""

        period_fast = self.kwargs.get('period_fast', 24)
        period_slow = self.kwargs.get('period_slow', 300)
        threshold_fast = self.kwargs.get('threshold_fast', 0.02)
        threshold_slow = self.kwargs.get('threshold_slow', 0.04)
        threshold_adx = self.kwargs.get('threshold_adx', 10.0)

        ta = TechnicalAnalysis(self.data)

        if (period_fast >= period_slow) or (threshold_fast >= threshold_slow) or (threshold_adx < 0.0):
            self.long_entry = pd.Series(False, index=self._index)
            self.long_exit = pd.Series(False, index=self._index)
            self.short_entry = pd.Series(False, index=self._index)
            self.short_exit = pd.Series(False, index=self._index)
            return

        pct_fast = ta.RETURN(period=period_fast)
        pct_slow = ta.RETURN(period=period_slow)
        adx = ta.ADX(period=period_fast)

        self.long_entry = (pct_fast > threshold_fast) & (pct_slow > threshold_slow) & (adx > threshold_adx)
        self.long_exit = (pct_fast < threshold_fast) & (pct_slow < threshold_slow) & (adx < threshold_adx)
        self.short_entry = (pct_fast < -threshold_fast) & (pct_slow < -threshold_slow) & (adx > threshold_adx)
        self.short_exit = (pct_fast > -threshold_fast) & (pct_slow > -threshold_slow) & (adx < threshold_adx)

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

class DynamicDCA(StrategyBase):
    """Dynamic Dollar-Cost Averaging strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            equity: float = 10000.0,
            position_size: float = 0.01,
            commission: float = 0.001,
            leverage: float = 1.0,
            **kwargs
        ) -> None:
        """Initialize the DynamicDCA strategy with data and parameters."""

        super().__init__(data, market_side, equity, position_size, commission, leverage)
        self.kwargs = kwargs

    def on_start(self) -> None:

        self._on_start()

        self.period = self.kwargs.get('period', 24 * 7)
        self.pct = self.kwargs.get('pct', 0.05)
        self.buffer_size = self.kwargs.get('buffer_size', 12)

        self.entry_buffer = 0
        self.exit_buffer = 0

        self.swing = SwingPoints(df=self.data).swing_retracement(period=self.period, pct=self.pct, lookahead_bias=False)
        self.atr = TechnicalAnalysis(df=self.data).ATR(period=self.period)

    def on_tick(self) -> None:

        entry_sig, exit_sig = (-1, 1) if self.market_side == 'long' else (1, -1)
        swing_last = self.swing.loc[(self.swing.index <= self.idx) & (self.swing != 0)]

        if swing_last.empty:
            entry_cond = False
            exit_cond = False
        else:
            swing_last = swing_last.values[-1]
            entry_cond = (
                (swing_last == entry_sig) &
                (self.idx >= self.entry_buffer)
            )
            exit_cond = (
                (swing_last == exit_sig) &
                (self.idx >= self.exit_buffer)
            )

        self._on_tick(entry_cond=entry_cond, exit_cond=exit_cond)

    def on_entry(self) -> None:
        """Handle entry logic for the strategy."""

        self.entry_buffer = self.idx + self.buffer_size
        self._on_entry()

    def on_exit(self) -> None:
        """Handle exit logic for the strategy."""

        self.exit_buffer = self.idx + self.buffer_size
        self._on_exit()

    def on_end(self) -> None:
        """Handle end logic for the strategy."""
        self._on_end()

    def check_orders(self) -> None:
        """Check and execute orders based on exit conditions."""

        #value_atr = self.atr.loc[self.idx]
        #if self.market_side == 'long':
        #    sl_fn = lambda price, multiplier: price - (multiplier * value_atr)
        #    tp_fn = lambda price, multiplier: price + (multiplier * value_atr)
        #elif self.market_side == 'short':
        #    sl_fn = lambda price, multiplier: price + (multiplier * value_atr)
        #    tp_fn = lambda price, multiplier: price - (multiplier * value_atr)

        self._check_orders()#(sl_fn=sl_fn, tp_fn=tp_fn)

class TurtleTrader(StrategyBase):
    """Turtle Trading strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            equity: float = 10000.0,
            position_size: float = 0.02,
            commission: float = 0.001,
            leverage: float = 1.0,
            **kwargs
        ) -> None:
        """Initialize the TurtleTrader strategy with data and parameters."""

        super().__init__(data, market_side, equity, position_size, commission, leverage)
        self.kwargs = kwargs

    def on_start(self) -> None:
        """Initialize strategy parameters on start."""
        self._on_start()

        self.period_entry = self.kwargs.get('period_entry', 20)
        self.period_exit = self.kwargs.get('period_exit', 10)
        self.pct_pyramid = self.kwargs.get('pct_pyramid', 0.01)
        self.position_size = self.kwargs.get('position_size', 0.02)
        self.max_positions = self.kwargs.get('max_positions', 10)
        self.sl_multiplier = self.kwargs.get('sl_multiplier', 2.0)

        self.atr = TechnicalAnalysis(df=self.data).ATR(period=20)

        self.dchannel_entry = TechnicalAnalysis(df=self.data).DCHANNEL(period=self.period_entry)
        self.dc_entry_upper = self.dchannel_entry[f'DCHANNEL_upper_{self.period_entry}'].shift(1)
        self.dc_entry_lower = self.dchannel_entry[f'DCHANNEL_lower_{self.period_entry}'].shift(1)

        self.dchannel_exit = TechnicalAnalysis(df=self.data).DCHANNEL(period=self.period_exit)
        self.dc_exit_upper = self.dchannel_exit[f'DCHANNEL_upper_{self.period_exit}'].shift(1)
        self.dc_exit_lower = self.dchannel_exit[f'DCHANNEL_lower_{self.period_exit}'].shift(1)

    def on_tick(self) -> None:
        """Handle tick updates for the strategy."""

        price = self._close.loc[self.idx]
        if self.market_side == 'long':
            entry_cond_breakout = (price > self.dc_entry_upper.loc[self.idx])
            exit_cond_breakout = (price < self.dc_exit_lower.loc[self.idx])

        elif self.market_side == 'short':
            entry_cond_breakout = (price < self.dc_entry_lower.loc[self.idx])
            exit_cond_breakout = (price > self.dc_exit_upper.loc[self.idx])

        self._on_tick(entry_cond=entry_cond_breakout, exit_cond=exit_cond_breakout)

        if self.idx_open_positions:
            entry_price, _, _ = self.entry_positions[self.idx_open_positions[-1]]
            if self.market_side == 'long':
                entry_cond_pyramid =  ((price / entry_price) - 1 >= self.pct_pyramid)
            elif self.market_side == 'short':
                entry_cond_pyramid = ((entry_price / price) - 1 >= self.pct_pyramid)

            self._on_tick(entry_cond=(entry_cond_breakout | entry_cond_pyramid), exit_cond=exit_cond_breakout)

    def on_entry(self) -> None:
        """Handle entry logic for the strategy."""

        value_atr = self.atr.loc[self.idx]
        if self.market_side == 'long':
            self.sl_fn = lambda price, multiplier: price - (multiplier * value_atr)
        else:
            self.sl_fn = lambda price, multiplier: price + (multiplier * value_atr)

        self._on_entry()

    def on_exit(self) -> None:
        """Handle exit logic for the strategy."""

        self._on_exit(exit_all=True)

        eq_curve = self.equity_evolution.copy()
        eq_curve[self.idx] = self.equity
        eq_curve = pd.Series(eq_curve)

        eq_cummax = eq_curve.cummax()
        drawdown = (eq_curve - eq_cummax) / eq_cummax
        drawdown_current = drawdown.iloc[self.idx].item()

        if drawdown_current < -0.05:
            self.position_size = self.kwargs.get('position_size', 0.02) * (1 + 2 * drawdown_current)
        else:
            self.position_size = self.kwargs.get('position_size', 0.02)

    def on_end(self) -> None:
        """Handle end logic for the strategy."""

        self._on_end()

    def check_orders(self) -> None:
        """Check and execute orders based on exit conditions."""

        self._check_orders(sl_fn=self.sl_fn, tp_fn=None)

class MomentumPctAtrDC(StrategyBase):
    """Momentum Percentage ATR strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            equity: float = 10000.0,
            position_size: float = 0.01,
            commission: float = 0.001,
            leverage: float = 1.0,
            **kwargs
        ) -> None:
        """Initialize the MomentumPctAtr strategy with data and parameters."""

        super().__init__(data, market_side, equity, position_size, commission, leverage)
        self.kwargs = kwargs

    def on_start(self) -> None:

        self._on_start()

        self.period_fast = self.kwargs.get('period_fast', 48)
        self.period_slow = self.kwargs.get('period_slow', 240)
        self.threshold_fast = self.kwargs.get('threshold_fast', 0.02)
        self.threshold_slow = self.kwargs.get('threshold_slow', 0.04)
        self.threshold_atr = self.kwargs.get('threshold_atr', 1.02)
        self.buffer_size = self.kwargs.get('buffer_size', 12)
        self.position_size = self.kwargs.get('position_size', 0.01)

        self.entry_buffer = 0
        self.exit_buffer = 0

        ta = TechnicalAnalysis(df=self.data)

        if (self.period_fast >= self.period_slow) or (self.threshold_fast >= self.threshold_slow) or (self.threshold_atr < 1.0):
            self.long_entry = pd.Series(False, index=self._index)
            self.long_exit = pd.Series(False, index=self._index)
            self.short_entry = pd.Series(False, index=self._index)
            self.short_exit = pd.Series(False, index=self._index)
            return

        pct_fast = ta.RETURN(period=self.period_fast)
        atr_fast = ta.ATR(period=self.period_fast)
        pct_slow = ta.RETURN(period=self.period_slow)
        atr_slow = ta.ATR(period=self.period_slow)

        dchannel_fast = ta.DCHANNEL(period=self.period_fast)

        self.long_entry = (
            (pct_fast > self.threshold_fast) &
            (pct_slow > self.threshold_slow) &
            (
                ((atr_fast / atr_slow) > self.threshold_atr) |
                (dchannel_fast[f'DCHANNEL_upper_{self.period_fast}'].shift(1) > self._close)
            )
        )
        self.long_exit = (
            (pct_fast < self.threshold_fast) &
            (pct_slow < self.threshold_slow) &
            (
                ((atr_fast / atr_slow) < self.threshold_atr) |
                (dchannel_fast[f'DCHANNEL_lower_{self.period_fast}'].shift(1) < self._close)
            )
        )
        self.short_entry = (
            (pct_fast < -self.threshold_fast) &
            (pct_slow < -self.threshold_slow) &
            ((atr_fast / atr_slow) > self.threshold_atr)
        )
        self.short_exit = (
            (pct_fast > -self.threshold_fast) &
            (pct_slow > -self.threshold_slow) &
            ((atr_fast / atr_slow) < self.threshold_atr)
        )

    def on_tick(self) -> None:
        """Handle tick updates for the strategy."""

        entry_cond = self.long_entry.loc[self.idx] if self.market_side == 'long' else self.short_entry.loc[self.idx]
        exit_cond = self.long_exit.loc[self.idx] if self.market_side == 'long' else self.short_exit.loc[self.idx]

        self._on_tick(entry_cond=entry_cond, exit_cond=exit_cond)

    def on_entry(self) -> None:
        """Handle entry logic for the strategy."""

        self.entry_buffer = self.idx + self.buffer_size
        self._on_entry()

    def on_exit(self) -> None:
        """Handle exit logic for the strategy."""

        self.exit_buffer = self.idx + self.buffer_size
        self._on_exit()

    def on_end(self) -> None:
        """Handle end logic for the strategy."""

        self._on_end()

class SwingStrategy(StrategyBase):
    """Retracement Based Swing Points strategy implementation."""

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str = 'long',
            equity: float = 10000.0,
            position_size: float = 0.01,
            commission: float = 0.001,
            leverage: float = 1.0,
            **kwargs
        ) -> None:
        """Initialize the SwingStrategy strategy with data and parameters."""

        self._index = data.index
        self._close = data['Close']
        super().__init__(data, market_side, equity, position_size, commission, leverage)
        self.kwargs = kwargs

    def on_start(self) -> None:
        """Initialize strategy parameters on start."""

        self._on_start()

        period = self.kwargs.get('period', 20)
        self.pct = self.kwargs.get('pct', 0.03)
        self.tp_multiplier = self.kwargs.get('tp_multiplier', 2.0)
        self.sl_multiplier = self.kwargs.get('sl_multiplier', 1.0)

        self.swing = SwingPoints(df=self.data).swing_retracement(period=period, pct=self.pct, lookahead_bias=False)

        self.entry_sig, self.exit_sig = (-1, 1) if self.market_side == 'long' else (1, -1)

    def on_tick(self) -> None:
        """Handle tick updates for the strategy."""

        entry_cond = (self.swing.loc[self.idx] == self.entry_sig)
        exit_cond = False #(self.swing.loc[self.idx] == self.exit_sig)

        self._on_tick(entry_cond=entry_cond, exit_cond=exit_cond)

    def on_entry(self) -> None:
        """Handle entry logic for the strategy."""

        if self.market_side == 'long':
            self.tp_fn = lambda price, multiplier: price * (1 + (self.pct * multiplier))
            self.sl_fn = lambda price, multiplier: price * (1 - (self.pct * multiplier))
        else:
            self.tp_fn = lambda price, multiplier: price * (1 - (self.pct * multiplier))
            self.sl_fn = lambda price, multiplier: price * (1 + (self.pct * multiplier))

        self._on_entry()

    def on_exit(self) -> None:
        """Handle exit logic for the strategy."""

        self._on_exit()

    def on_end(self) -> None:
        """Handle end logic for the strategy."""

        self._on_end()

    def check_orders(self) -> None:
        """Check and execute orders based on exit conditions."""

        self._check_orders(sl_fn=self.sl_fn, tp_fn=self.tp_fn)

