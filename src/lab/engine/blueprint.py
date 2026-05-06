from abc import ABC, abstractmethod
from collections.abc import Callable

import pandas as pd
import numpy as np

class SequentialBlueprint(ABC):
    """Sequential strategy blueprint: bar-by-bar strategy blueprint with optional SL/TP and leverage."""

    def __init__(
            self,
            data: pd.DataFrame,
        ) -> None:
        """Initialize the strategy blueprint with market data and parameters."""
        self.data = data.reset_index()
    
    @abstractmethod
    def on_start(self) -> None:
        """
        Compute indicators, set sl/tp functions, etc.
        If sl_fn or tp_fn are not None, each must be a function that takes in
        (entry_price) and returns the respective stop-loss or take-profit price.
        """
        self.sl_fn: Callable[..., float] | None = None
        self.tp_fn: Callable[..., float] | None = None

    @abstractmethod
    def on_tick(self) -> None:
        """Per-bar signal logic. Must assign entry_signal & exit_signal attributes."""
        self.entry_signal: bool = True
        self.exit_signal: bool = True
    
    def on_entry(self) -> None:
        """Pre-entry hook. Base '_on_entry' runs automatically after this."""

    def on_exit(self) -> None:
        """Pre-exit hook. Must assign exit_all attribute. Base '_on_exit' runs automatically after this."""
        self.exit_all: bool = False

    def on_end(self) -> None:
        """Pre-end hook. Base '_on_end' (force-close + equity DF) runs after."""

    def _on_start(
            self,
            position_size: float
        ) -> None:
        """Set up initial conditions and variables for the strategy."""

        self.idx = 0
        self.idx_end = len(self.data) - 1
        self.idx_dt = self.data['Time'].to_dict()
        self.max_positions = int(1 / position_size)

        self.entry_positions = {}
        self.exit_positions = {}
        self.equity_evolution = {}

        self._index = self.data.index
        self._open = self.data['Open']
        self._close = self.data['Close']
        self._high = self.data['High']
        self._low = self.data['Low']
        self._volume = self.data['Volume']

    def _on_tick(
            self,
            leverage: float
        ) -> None:
        """Execute the strategy logic on each tick."""

        self.n_entry, self.n_exit = len(self.entry_positions), len(self.exit_positions)
        self.n_positions = self.n_entry - self.n_exit

        self.entry_condition = (self.n_entry < self.n_exit + self.max_positions) & self.entry_signal
        self.exit_condition = (self.n_entry > self.n_exit) & self.exit_signal
        has_orders = (self.sl_fn is not None) or (self.tp_fn is not None)
        self.order_condition = has_orders & (self.n_entry > self.n_exit)
        self.leverage_condition = (leverage > 1.0) & (self.n_entry > self.n_exit)
        self.idx_open_positions = [idx_entry for idx_entry in self.entry_positions if idx_entry not in self.exit_positions]

    def _on_entry(
            self,
            position_size: float
        ) -> None:
        """Handle entry logic for the strategy."""

        entry_price = self._close.iloc[self.idx]
        entry_equity = self.equity * position_size
        entry_size = entry_equity / entry_price # Asset amount
        self.entry_positions[self.idx] = (entry_price, entry_equity, entry_size)

    def _on_exit(
            self,
            market_side: str,
            commission: float,
            leverage: float
        ) -> None:
        """Handle exit logic for the strategy."""

        exit_price = self._close.iloc[self.idx]

        idxs_entry = [self.idx_open_positions.pop(0)] if not self.exit_all else self.idx_open_positions
        for idx_entry in idxs_entry:
            _, entry_equity, entry_size = self.entry_positions[idx_entry]
            exit_equity = entry_size * exit_price # Dollar amount

            if market_side == 'long':
                profit_commission = (entry_equity * commission + exit_equity * commission)
                profit = (exit_equity - entry_equity - profit_commission) * leverage

            elif market_side == 'short':
                profit_commission = (entry_equity * commission + exit_equity * commission)
                profit = (entry_equity - exit_equity - profit_commission) * leverage

            self.equity += profit
            self.exit_positions[idx_entry] = (self.idx, exit_price)

    def _on_end(
            self,
            market_side: str,
            commission: float,
            leverage: float
        ) -> None:
        """Handle end logic for the strategy."""

        exit_price = self._close.iloc[self.idx_end]
        idx_open_positions = [idx_entry for idx_entry in self.entry_positions if idx_entry not in self.exit_positions]

        for idx_entry in idx_open_positions:
            _, entry_equity, entry_size = self.entry_positions[idx_entry]
            exit_equity = entry_size * exit_price

            if market_side == 'long':
                profit_commission = (entry_equity * commission + exit_equity * commission)
                profit = (exit_equity - entry_equity - profit_commission) * leverage

            elif market_side == 'short':
                profit_commission = (entry_equity * commission + exit_equity * commission)
                profit = (entry_equity - exit_equity - profit_commission) * leverage

            self.equity += profit
            self.exit_positions[idx_entry] = (self.idx_end, exit_price)

        self.equity_evolution[self.idx_end] = self.equity
        self.equity_evolution = pd.DataFrame(self.equity_evolution.values(), columns=['Equity']).reset_index().rename(columns={'index': 'Time'})
        self.equity_evolution['Time'] = self.equity_evolution['Time'].map(self.idx_dt)

    def _check_orders(
            self,
            market_side: str,
            commission: float,
            leverage: float
        ) -> None:
        """Check and execute orders based on entry and exit conditions."""

        if (self.sl_fn is None) and (self.tp_fn is None):
            return

        high = self._high.iloc[self.idx]
        low = self._low.iloc[self.idx]

        for idx_entry in self.idx_open_positions:

            entry_price, entry_equity, entry_size = self.entry_positions[idx_entry]

            if market_side == 'long':
                if self.tp_fn is not None:
                    take_profit = self.tp_fn(entry_price)
                    if high >= take_profit:
                        exit_equity = entry_size * take_profit
                        profit_commission = (entry_equity * commission + exit_equity * commission)
                        profit = (exit_equity - entry_equity - profit_commission) * leverage

                        self.equity += profit
                        self.exit_positions[idx_entry] = (self.idx, take_profit)
                        continue

                if self.sl_fn is not None:
                    stop_loss = self.sl_fn(entry_price)
                    if low <= stop_loss:
                        exit_equity = entry_size * stop_loss
                        profit_commission = (entry_equity * commission + exit_equity * commission)
                        profit = (exit_equity - entry_equity - profit_commission) * leverage

                        self.equity += profit
                        self.exit_positions[idx_entry] = (self.idx, stop_loss)

            elif market_side == 'short':
                if self.tp_fn is not None:
                    take_profit = self.tp_fn(entry_price)
                    if low <= take_profit:
                        exit_equity = entry_size * take_profit
                        profit_commission = (entry_equity * commission + exit_equity * commission)
                        profit = (entry_equity - exit_equity - profit_commission) * leverage

                        self.equity += profit
                        self.exit_positions[idx_entry] = (self.idx, take_profit)
                        continue

                if self.sl_fn is not None:
                    stop_loss = self.sl_fn(entry_price)
                    if high >= stop_loss:
                        exit_equity = entry_size * stop_loss
                        profit_commission = (entry_equity * commission + exit_equity * commission)
                        profit = (entry_equity - exit_equity - profit_commission) * leverage

                        self.equity += profit
                        self.exit_positions[idx_entry] = (self.idx, stop_loss)

    def _check_leverage(
            self,
            market_side: str,
            commission: float,
            leverage: float
        ) -> None:
        """Check and execute leverage conditions based on current equity and positions."""

        price = self._close.iloc[self.idx]
        max_allowed_drawdown = -1 / leverage

        open_positions = list(self.entry_positions.items())[self.n_exit:]

        for idx_entry, (entry_price, entry_equity, _) in open_positions:

            if market_side == 'long':
                position_return = (price - entry_price) / entry_price
            elif market_side == 'short':
                position_return = (entry_price - price) / entry_price

            if position_return < max_allowed_drawdown:
                exit_equity = 0
                profit_commission = (entry_equity * commission)
                profit = exit_equity - entry_equity - profit_commission
                equity += profit
                self.exit_positions[idx_entry] = (self.idx, price)

    def _get_signals(
            self,
            market_side: str,
            commission: float,
            position_size: float,
            leverage: float
        ) -> tuple:
        """Generate long trading signals based on a series of actions."""

        self._on_start(
            position_size=position_size
        )
        self.on_start()

        while self.idx < self.idx_end:

            self.on_tick()
            self._on_tick(
                leverage=leverage
            )

            if self.entry_condition:
                self.on_entry()
                self._on_entry(
                    position_size=position_size
                )

            if self.exit_condition:
                self.on_exit()
                self._on_exit(
                    market_side=market_side,
                    commission=commission,
                    leverage=leverage
                )

            if self.order_condition:
                self._check_orders(
                    market_side=market_side,
                    commission=commission,
                    leverage=leverage
                )

            if self.leverage_condition:
                self._check_leverage(
                    market_side=market_side,
                    commission=commission,
                    leverage=leverage
                )

            self.equity_evolution[self.idx] = self.equity
            self.idx += 1

        self.on_end()
        self._on_end(
            market_side=market_side,
            commission=commission,
            leverage=leverage
        )

    def _get_positions(
            self,
            entry_positions: dict,
            exit_positions: dict
        ) -> pd.DataFrame:

        entry_pos = pd.DataFrame(entry_positions.values(), columns=['EntryPrice', 'EntryEquity', 'EntrySize'])
        entry_pos['EntryTime'] = pd.Series(entry_positions.keys())
        exit_pos = pd.DataFrame(exit_positions.values(), columns=['ExitTime', 'ExitPrice'])
        exit_pos['EntryTime'] = pd.Series(exit_positions.keys())

        positions = entry_pos.merge(exit_pos, on='EntryTime', how='inner')
        positions['EntryTime'] = positions['EntryTime'].map(self.idx_dt)
        positions['ExitTime'] = positions['ExitTime'].map(self.idx_dt)
        positions = positions[['EntryEquity', 'EntrySize', 'EntryTime', 'EntryPrice', 'ExitTime', 'ExitPrice']]

        return positions

    def _get_trades(
            self,
            equity_evolution: dict
        ) -> pd.DataFrame:

        trades = equity_evolution.groupby('Equity', as_index=False).aggregate({'Time': ['first', 'last']})
        trades.columns = ['Equity', 'EntryTime', 'ExitTime']
        trades = trades.sort_values(by='ExitTime', ignore_index=True)
        trades['ReturnPct'] = trades['Equity'].pct_change()
        trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1
        trades = trades.dropna()

        return trades

    def run(
            self,
            market_side: str,
            commission: float = 0.0,
            position_size: float = 1.0,
            leverage: float = 1.0,
            equity: float = 10000.0
        ) -> tuple:
        """Run the strategy and return entry and exit positions along with equity evolution."""
        self.equity = equity
        self._get_signals(
            market_side=market_side,
            commission=commission,
            position_size=position_size,
            leverage=leverage
        )
        trades = self._get_trades(self.equity_evolution)
        return trades, self.equity_evolution

class VectorizedBlueprint(ABC):
    """Vectorized strategy blueprint: entry/exit series and run() return trades and signals."""

    def __init__(self, data: pd.DataFrame) -> None:
        """
        Initialize with OHLCV data and commission.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV DataFrame (index = time).
        """
        self.data = data
    
    @abstractmethod
    def on_start(self) -> None:
        """Compute long_entry, long_exit, short_entry, short_exit."""
        _false = pd.Series(False, index=self.data.index)
        self.long_entry  = _false
        self.long_exit   = _false
        self.short_entry = _false
        self.short_exit  = _false

    def _get_signals(
            self,
            market_side: str,
            long_entry: pd.Series | bool = False,
            long_exit: pd.Series | bool = False,
            short_entry: pd.Series | bool = False,
            short_exit: pd.Series | bool = False
        ) -> pd.Series | pd.DataFrame:
        """Generate trading signals based on entry and exit conditions for long and short positions."""

        if (market_side == 'long') & (long_entry.sum() > 0):
            signals = pd.Series(
                data = np.select([long_entry, long_exit], [1, -1], default=0),
                name = market_side, index = self.data.index
            )
        elif (market_side == 'short') & (short_entry.sum() > 0):
            signals = pd.Series(
                data = np.select([short_entry, short_exit], [-1, 1], default=0),
                name = market_side, index = self.data.index
            )
        elif (market_side == 'both') & (long_entry.sum() > 0 and short_entry.sum() > 0):
            _long = pd.Series(
                data = np.select([long_entry, (short_entry | long_exit)], [1, -1], default=0),
                name = 'long', index = self.data.index
            )
            _short = pd.Series(
                data = np.select([short_entry, (long_entry | short_exit)], [-1, 1], default=0),
                name = 'short', index = self.data.index
            )
            signals = pd.concat(objs = [_long, _short], axis = 1)
        else:
            signals = pd.Series(0, index=self.data.index, name=market_side)

        return signals

    def _get_trades(
            self,
            market_side: str,
            commission: float,
            signals: pd.DataFrame | pd.Series
        ) -> pd.DataFrame:

        if isinstance(signals, pd.Series):

            if signals[signals != 0].empty:
                return pd.DataFrame()

            sig = signals[signals != 0]
            sig = sig.diff().fillna(sig.iloc[0])
            sig = sig[sig != 0]

            df_trades = pd.concat([self.data, signals], axis=1).loc[sig.index]

            trades = self._build_trades(
                df_trades=df_trades,
                market_side=market_side,
                commission=commission
            )

            if trades.empty:
                return pd.DataFrame(columns=['EntryTime', 'EntryPrice', 'ExitTime', 'ExitPrice', 'ReturnPct', 'EquityCurve'])

            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1
            
            return trades

        elif isinstance(signals, pd.DataFrame):

            trades = []
            sides = ['long', 'short']
            for market_side in sides:
                signal = signals[market_side]

                if signal[signal != 0].empty:
                    trades.append(pd.DataFrame())
                    continue

                sig = signal[signal != 0]
                sig = sig.diff().fillna(sig.iloc[0])
                sig = sig[sig != 0]

                df_trades = pd.concat([self.data, signal], axis=1).loc[sig.index]

                mkt_trades = self._build_trades(
                    df_trades=df_trades,
                    market_side=market_side,
                    commission=commission
                )
                mkt_trades['ReturnPct'] = mkt_trades['ReturnPct'] * (1 / len(sides))

                trades.append(mkt_trades)

            trades = pd.concat(trades, axis=0, ignore_index=True)
            if trades.empty:
                return pd.DataFrame(columns=['EntryTime', 'EntryPrice', 'ExitTime', 'ExitPrice', 'ReturnPct', 'EquityCurve'])
            
            trades = trades.groupby('ExitTime', as_index=False).agg({'EntryTime': 'first', 'ReturnPct': 'sum'})
            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            return trades

    def _build_trades(
            self,
            df_trades: pd.DataFrame,
            market_side: str,
            commission: float,
            exit_last_entry: bool = True
        ) -> pd.DataFrame:

        if df_trades.empty:
            return pd.DataFrame()

        entry_signal, exit_signal = (1, -1) if market_side == 'long' else (-1, 1)

        if df_trades[market_side].iloc[0] == exit_signal:
            df_trades = df_trades.iloc[1:]

        if df_trades[market_side].iloc[-1] == entry_signal:
            if exit_last_entry:
                last_tick = self.data.iloc[-1].copy()
                last_tick[market_side] = exit_signal
                df_trades = pd.concat([df_trades, last_tick.to_frame().T], axis=0)
            else:
                df_trades = df_trades.iloc[:-1]

        if df_trades.empty:
            return pd.DataFrame()

        df_entry = df_trades.loc[df_trades[market_side] == entry_signal]
        df_exit = df_trades.loc[df_trades[market_side] == exit_signal]

        trades = pd.DataFrame({
            'EntryTime': df_entry.index.tolist(),
            'EntryPrice': df_entry['Close'].to_list(),
            'ExitTime': df_exit.index.tolist(),
            'ExitPrice': df_exit['Close'].to_list()
        })

        if market_side == 'long':
            entry_price_commissioned = trades['EntryPrice'] * (1 + commission)
            exit_price_commissioned = trades['ExitPrice'] * (1 - commission)
            trades['ReturnPct'] = (
                (exit_price_commissioned - entry_price_commissioned) / entry_price_commissioned
            ).fillna(0)
        elif market_side == 'short':
            entry_price_commissioned = trades['EntryPrice'] * (1 - commission)
            exit_price_commissioned = trades['ExitPrice'] * (1 + commission)
            trades['ReturnPct'] = (
                (entry_price_commissioned - exit_price_commissioned) / entry_price_commissioned
            ).fillna(0)

        return trades

    def run(
            self,
            market_side: str,
            commission: float = 0.0
        ) -> tuple[pd.DataFrame, pd.Series | pd.DataFrame]:
        """
        Run the vectorized strategy: compute signals and build trades DataFrame.

        Returns
        -------
        tuple[pd.DataFrame, pd.Series | pd.DataFrame]
            (trades, signals): trades DataFrame and signals Series or DataFrame.
        """
        self.on_start()

        signals = self._get_signals(
            market_side=market_side,
            long_entry=self.long_entry,
            long_exit=self.long_exit,
            short_entry=self.short_entry,
            short_exit=self.short_exit
        )
        trades = self._get_trades(
            market_side=market_side,
            commission=commission,
            signals=signals
        )

        return trades, signals
