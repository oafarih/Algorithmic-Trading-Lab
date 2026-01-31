from typing import Any, Callable, Union

import pandas as pd
import numpy as np

class StrategyBase:

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str,
            equity: float,
            position_size: float,
            commission: float,
            leverage: float
        ):
        """Initialize the strategy blueprint with market data and parameters."""

        self.data = data.reset_index()
        self.market_side = market_side
        self.equity = equity
        self.position_size = position_size
        self.commission = commission
        self.leverage = leverage
        self.sl_multiplier = 0.0
        self.tp_multiplier = 0.0

    def _on_start(self) -> None:
        """Set up initial conditions and variables for the strategy."""

        self.idx = 0
        self.idx_end = len(self.data) - 1
        self.idx_dt = self.data['Time'].to_dict()
        self.max_positions = int(1 / self.position_size)

        self.entry_positions = {}
        self.exit_positions = {}
        self.equity_evolution = {}

        self._index = self.data.index
        self._open = self.data['Open']
        self._close = self.data['Close']
        self._high = self.data['High']
        self._low = self.data['Low']
        self._volume = self.data['Volume']

    def _on_tick(self, entry_cond: bool = True, exit_cond: bool = True) -> None:
        """Execute the strategy logic on each tick."""

        self.n_entry, self.n_exit = len(self.entry_positions), len(self.exit_positions)
        self.n_positions = self.n_entry - self.n_exit

        self.entry_condition = (self.n_entry < self.n_exit + self.max_positions) & entry_cond
        self.exit_condition = (self.n_entry > self.n_exit) & exit_cond
        self.order_condition = ((self.sl_multiplier > 0.0) | (self.tp_multiplier > 0.0)) & (self.n_entry > self.n_exit)
        self.leverage_condition = (self.leverage > 1.0) & (self.n_entry > self.n_exit)
        self.idx_open_positions = [idx_entry for idx_entry in self.entry_positions if idx_entry not in self.exit_positions]

    def _on_entry(self) -> None:
        """Handle entry logic for the strategy."""

        entry_price = self._close.iloc[self.idx]
        entry_equity = self.equity * self.position_size
        entry_size = entry_equity / entry_price # Asset amount
        self.entry_positions[self.idx] = (entry_price, entry_equity, entry_size)

    def _on_exit(self, exit_all: bool = False) -> None:
        """Handle exit logic for the strategy."""

        exit_price = self._close.iloc[self.idx]

        idxs_entry = [self.idx_open_positions.pop(0)] if not exit_all else self.idx_open_positions
        for idx_entry in idxs_entry:
            _, entry_equity, entry_size = self.entry_positions[idx_entry]
            exit_equity = entry_size * exit_price  # Dollar amount

            if self.market_side == 'long':
                profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                profit = (exit_equity - entry_equity - profit_commission) * self.leverage

            elif self.market_side == 'short':
                profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                profit = (entry_equity - exit_equity - profit_commission) * self.leverage

            self.equity += profit
            self.exit_positions[idx_entry] = (self.idx, exit_price)

    def _on_end(self) -> None:
        """Handle end logic for the strategy."""

        exit_price = self._close.iloc[self.idx_end]
        idx_open_positions = [idx_entry for idx_entry in self.entry_positions if idx_entry not in self.exit_positions]

        for idx_entry in idx_open_positions:
            _, entry_equity, entry_size = self.entry_positions[idx_entry]
            exit_equity = entry_size * exit_price

            if self.market_side == 'long':
                profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                profit = (exit_equity - entry_equity - profit_commission) * self.leverage

            elif self.market_side == 'short':
                profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                profit = (entry_equity - exit_equity - profit_commission) * self.leverage

            self.equity += profit
            self.exit_positions[idx_entry] = (self.idx_end, exit_price)

        self.equity_evolution[self.idx_end] = self.equity
        self.equity_evolution = pd.DataFrame(self.equity_evolution.values(), columns=['Equity']).reset_index().rename(columns={'index': 'Time'})
        self.equity_evolution['Time'] = self.equity_evolution['Time'].map(self.idx_dt)

    def _check_orders(self, sl_fn: Union[Callable, None] = None, tp_fn: Union[Callable, None] = None) -> None:
        """Check and execute orders based on entry and exit conditions."""

        if (sl_fn is None) and (tp_fn is None):
            #atr_value = self.atr.iloc[self.idx]
            #sl_fn = lambda price, multiplier: price - (atr_value * multiplier) if self.market_side == 'long' else price + (atr_value * multiplier)
            #tp_fn = lambda price, multiplier: price + (atr_value * multiplier) if self.market_side == 'long' else price - (atr_value * multiplier)
            return

        high = self._high.iloc[self.idx]
        low = self._low.iloc[self.idx]

        for idx_entry in self.idx_open_positions:

            entry_price, entry_equity, entry_size = self.entry_positions[idx_entry]

            if self.market_side == 'long':
                stop_loss = -np.inf if (sl_fn is None) or (self.sl_multiplier == 0) else sl_fn(entry_price, self.sl_multiplier)
                take_profit = np.inf if (tp_fn is None) or (self.tp_multiplier == 0) else tp_fn(entry_price, self.tp_multiplier)

                if high >= take_profit:
                    exit_equity = entry_size * take_profit
                    profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                    profit = (exit_equity - entry_equity - profit_commission) * self.leverage

                    self.equity += profit
                    self.exit_positions[idx_entry] = (self.idx, take_profit)

                elif low <= stop_loss:
                    exit_equity = entry_size * stop_loss
                    profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                    profit = (exit_equity - entry_equity - profit_commission) * self.leverage

                    self.equity += profit
                    self.exit_positions[idx_entry] = (self.idx, stop_loss)

            elif self.market_side == 'short':
                stop_loss = np.inf if (sl_fn is None) or (self.sl_multiplier == 0) else sl_fn(entry_price, self.sl_multiplier)
                take_profit = -np.inf if (tp_fn is None) or (self.tp_multiplier == 0) else tp_fn(entry_price, self.tp_multiplier)

                if low <= take_profit:
                    exit_equity = entry_size * take_profit
                    profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                    profit = (entry_equity - exit_equity - profit_commission) * self.leverage

                    self.equity += profit
                    self.exit_positions[idx_entry] = (self.idx, take_profit)

                elif high >= stop_loss:
                    exit_equity = entry_size * stop_loss
                    profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                    profit = (entry_equity - exit_equity - profit_commission) * self.leverage

                    self.equity += profit
                    self.exit_positions[idx_entry] = (self.idx, stop_loss)

    def _check_leverage(self) -> None:
        """Check and execute leverage conditions based on current equity and positions."""

        price = self._close.iloc[self.idx]
        max_allowed_drawdown = -1 / self.leverage

        open_positions = list(self.entry_positions.items())[self.n_exit:]

        for idx_entry, (entry_price, entry_equity, _) in open_positions:

            if self.market_side == 'long':
                position_return = (price - entry_price) / entry_price
            elif self.market_side == 'short':
                position_return = (entry_price - price) / entry_price

            if position_return < max_allowed_drawdown:
                exit_equity = 0
                profit_commission = (entry_equity * self.commission)
                profit = exit_equity - entry_equity - profit_commission
                equity += profit
                self.exit_positions[idx_entry] = (self.idx, price)

    def _get_signals(self) -> tuple:
        """Generate long trading signals based on a series of actions."""

        self.on_start()

        while self.idx < self.idx_end:

            self.on_tick()

            if self.entry_condition:
                self.on_entry()

            if self.exit_condition:
                self.on_exit()

            if self.order_condition:
                self.check_orders()

            if self.leverage_condition:
                self._check_leverage()

            self.equity_evolution[self.idx] = self.equity
            self.idx += 1

        self.on_end()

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

    def run(self) -> tuple:
        """Run the strategy and return entry and exit positions along with equity evolution."""

        self._get_signals()
        #positions = self._get_positions(self.entry_positions, self.exit_positions)
        trades = self._get_trades(self.equity_evolution)

        return trades, self.equity_evolution

class StrategyVectBase:

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str,
            commission: float
        ) -> None:

        self.data = data
        self.market_side = market_side
        self.commission = commission

        self._index = data.index

    def _get_signals(
            self,
            long_entry: pd.Series | bool = False,
            long_exit: pd.Series | bool = False,
            short_entry: pd.Series | bool = False,
            short_exit: pd.Series | bool = False
        ) -> Union[pd.Series, pd.DataFrame]:
        """Generate trading signals based on entry and exit conditions for long and short positions."""

        if (self.market_side == 'long') & (long_entry.sum() > 0):
            signals = pd.Series(
                data = np.select([long_entry, long_exit], [1, -1], default=0),
                name = self.market_side, index = self._index
            )
        elif (self.market_side == 'short') & (short_entry.sum() > 0):
            signals = pd.Series(
                data = np.select([short_entry, short_exit], [-1, 1], default=0),
                name = self.market_side, index = self._index
            )
        elif (self.market_side == 'both') & (long_entry.sum() > 0 and short_entry.sum() > 0):
            _long = pd.Series(
                data = np.select([long_entry, (short_entry | long_exit)], [1, -1], default=0),
                name = 'long', index = self._index
            )
            _short = pd.Series(
                data = np.select([short_entry, (long_entry | short_exit)], [-1, 1], default=0),
                name = 'short', index = self._index
            )
            signals = pd.concat(objs = [_long, _short], axis = 1)
        else:
            signals = pd.Series(0, index=self._index, name=self.market_side)

        return signals

    def _get_trades(
            self,
            signals: Union[pd.DataFrame, pd.Series]
        ) -> pd.DataFrame:

        if isinstance(signals, pd.Series):

            if signals[signals != 0].empty:
                return pd.DataFrame()

            sig = signals[signals != 0]
            sig = sig.diff().fillna(sig.iloc[0])
            sig = sig[sig != 0]

            df_trades = pd.concat([self.data, signals], axis=1).loc[sig.index]

            trades = self._trades(
                df=self.data,
                df_trades=df_trades,
                market_side=self.market_side,
                commission=self.commission
            )

            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            self.data['AssetReturns'] = self.data["Close"].pct_change().fillna(0)

            if not trades.empty:
                entry_positions = self.data.index.searchsorted(trades['EntryTime']) + 1
                exit_positions  = self.data.index.searchsorted(trades['ExitTime'], side='right')
                in_market = np.zeros(len(self.data), dtype=bool)
                
                for entry_pos, exit_pos in zip(entry_positions, exit_positions):
                    entry_pos = min(entry_pos, len(self._index))
                    exit_pos = min(exit_pos, len(self._index))
                    if entry_pos < exit_pos:
                        in_market[entry_pos:exit_pos] = True
            
            sign = 1 if self.market_side == 'long' else -1
            self.data['StrategyReturns'] = np.where(in_market, sign * self.data['AssetReturns'], 0.0)

            if not trades.empty:
                strategy_col = self.data.columns.get_loc('StrategyReturns')

                valid_entry = entry_positions[entry_positions < len(self._index)]
                self.data.iloc[valid_entry, strategy_col] -= self.commission

                exit_bars = self._index.searchsorted(trades['ExitTime'])
                valid_exit = exit_bars[exit_bars < len(self._index)]
                self.data.iloc[valid_exit, strategy_col] -= self.commission

            self.data['EquityCurve'] = (self.data['StrategyReturns'] + 1).cumprod() - 1
            eq_curve = self.data['EquityCurve'] + 1
            self.data['Drawdown'] = (eq_curve - eq_curve.cummax()) / eq_curve.cummax()
            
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

                mkt_trades = self._trades(
                    df=self.data,
                    df_trades=df_trades,
                    market_side=market_side,
                    commission=self.commission
                )
                mkt_trades['ReturnPct'] = mkt_trades['ReturnPct'] * (1 / len(sides))

                trades.append(mkt_trades)

            trades = pd.concat(trades, axis=0, ignore_index=True)
            if trades.empty:
                return pd.DataFrame()
            
            trades = trades.groupby('ExitTime', as_index=False).agg({'EntryTime': 'first', 'ReturnPct': 'sum'})
            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            return trades

    def _trades(
            self,
            df: pd.DataFrame,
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
                last_tick = df.iloc[-1].copy()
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

    def run(self) -> tuple:

        self.on_start()

        signals = self._get_signals(
            long_entry=self.long_entry,
            long_exit=self.long_exit,
            short_entry=self.short_entry,
            short_exit=self.short_exit
        )
        trades = self._get_trades(signals)

        return trades, signals
