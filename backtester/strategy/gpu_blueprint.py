
from typing import Callable, Union
import pandas as pd
import numpy as np
import cupy as cp

class StrategyBaseGPU:

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str,
            equity: float,
            position_size: float,
            commission: float,
            leverage: float
        ):
        """Initialize the strategy with data moved to GPU."""
        
        self.data = data.reset_index()
        self.market_side = market_side
        self.equity = equity
        self.position_size = position_size
        self.commission = commission
        self.leverage = leverage
        self.sl_multiplier = 0.0
        self.tp_multiplier = 0.0
        
        # Move price data to GPU immediately
        self._open_gpu = cp.array(data['Open'].values, dtype=cp.float32)
        self._close_gpu = cp.array(data['Close'].values, dtype=cp.float32)
        self._high_gpu = cp.array(data['High'].values, dtype=cp.float32)
        self._low_gpu = cp.array(data['Low'].values, dtype=cp.float32)
        self._volume_gpu = cp.array(data['Volume'].values, dtype=cp.float32)
        
        # Keep time index on CPU (for final results)
        self.idx_dt = self.data['Time'].to_dict()
        
    def _on_start(self) -> None:
        """Set up initial conditions and variables for the strategy."""
        
        self.idx = 0
        self.idx_end = len(self.data) - 1
        self.max_positions = int(1 / self.position_size)
        
        self.entry_positions = {}
        self.exit_positions = {}
        self.equity_evolution = {}
        
        # Keep CPU versions for compatibility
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
        """Handle entry logic - uses GPU data."""
        
        entry_price = float(self._close_gpu[self.idx])  # Get from GPU
        entry_equity = self.equity * self.position_size
        entry_size = entry_equity / entry_price
        self.entry_positions[self.idx] = (entry_price, entry_equity, entry_size)
    
    def _on_exit(self, exit_all: bool = False) -> None:
        """Handle exit logic - uses GPU data."""
        
        exit_price = float(self._close_gpu[self.idx])  # Get from GPU
        
        idxs_entry = [self.idx_open_positions.pop(0)] if not exit_all else self.idx_open_positions
        for idx_entry in idxs_entry:
            _, entry_equity, entry_size = self.entry_positions[idx_entry]
            exit_equity = entry_size * exit_price
            
            if self.market_side == 'long':
                profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                profit = (exit_equity - entry_equity - profit_commission) * self.leverage
            
            elif self.market_side == 'short':
                profit_commission = (entry_equity * self.commission + exit_equity * self.commission)
                profit = (entry_equity - exit_equity - profit_commission) * self.leverage
            
            self.equity += profit
            self.exit_positions[idx_entry] = (self.idx, exit_price)
    
    def _on_end(self) -> None:
        """Handle end logic - uses GPU data."""
        
        exit_price = float(self._close_gpu[self.idx_end])  # Get from GPU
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
        self.equity_evolution = pd.DataFrame(
            self.equity_evolution.values(), 
            columns=['Equity']
        ).reset_index().rename(columns={'index': 'Time'})
        self.equity_evolution['Time'] = self.equity_evolution['Time'].map(self.idx_dt)
    
    def _check_orders(self, sl_fn: Union[Callable, None] = None, tp_fn: Union[Callable, None] = None) -> None:
        """Check and execute orders - uses GPU data."""
        
        if (sl_fn is None) and (tp_fn is None):
            return
        
        high = float(self._high_gpu[self.idx])  # Get from GPU
        low = float(self._low_gpu[self.idx])    # Get from GPU
        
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
        """Check and execute leverage conditions - uses GPU data."""
        
        price = float(self._close_gpu[self.idx])  # Get from GPU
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
                self.equity += profit
                self.exit_positions[idx_entry] = (self.idx, price)
    
    def _get_signals(self) -> tuple:
        """Generate trading signals based on a series of actions."""
        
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
    
    def _get_positions(self, entry_positions: dict, exit_positions: dict) -> pd.DataFrame:
        """Get positions DataFrame."""
        
        entry_pos = pd.DataFrame(entry_positions.values(), columns=['EntryPrice', 'EntryEquity', 'EntrySize'])
        entry_pos['EntryTime'] = pd.Series(entry_positions.keys())
        exit_pos = pd.DataFrame(exit_positions.values(), columns=['ExitTime', 'ExitPrice'])
        exit_pos['EntryTime'] = pd.Series(exit_positions.keys())
        
        positions = entry_pos.merge(exit_pos, on='EntryTime', how='inner')
        positions['EntryTime'] = positions['EntryTime'].map(self.idx_dt)
        positions['ExitTime'] = positions['ExitTime'].map(self.idx_dt)
        positions = positions[['EntryEquity', 'EntrySize', 'EntryTime', 'EntryPrice', 'ExitTime', 'ExitPrice']]
        
        return positions
    
    def _get_trades(self, equity_evolution: pd.DataFrame) -> pd.DataFrame:
        """Get trades DataFrame."""
        
        trades = equity_evolution.groupby('Equity', as_index=False).aggregate({'Time': ['first', 'last']})
        trades.columns = ['Equity', 'EntryTime', 'ExitTime']
        trades = trades.sort_values(by='ExitTime', ignore_index=True)
        trades['ReturnPct'] = trades['Equity'].pct_change()
        trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1
        trades = trades.dropna()
        
        return trades
    
    def run(self) -> tuple:
        """Run the strategy and return trades and equity evolution."""
        
        self._get_signals()
        trades = self._get_trades(self.equity_evolution)
        
        return trades, self.equity_evolution

class StrategyVectBaseGPU:

    def __init__(
            self,
            data: pd.DataFrame,
            market_side: str,
            commission: float
        ) -> None:

        self.data = data.copy()
        self.market_side = market_side
        self.commission = commission
        self._index = data.index
        
        # Move core price data to GPU immediately
        self._close_gpu = cp.array(data['Close'].values, dtype=cp.float32)
        self._open_gpu = cp.array(data['Open'].values, dtype=cp.float32)
        self._high_gpu = cp.array(data['High'].values, dtype=cp.float32)
        self._low_gpu = cp.array(data['Low'].values, dtype=cp.float32)
        
        # Keep time column on CPU (needed for final results)
        self._time = data['Time'].values if 'Time' in data.columns else data.index.values

    def _get_signals(
            self,
            long_entry: Union[pd.Series, cp.ndarray, bool] = False,
            long_exit: Union[pd.Series, cp.ndarray, bool] = False,
            short_entry: Union[pd.Series, cp.ndarray, bool] = False,
            short_exit: Union[pd.Series, cp.ndarray, bool] = False
        ) -> Union[pd.Series, pd.DataFrame]:
        """Generate trading signals on GPU based on entry and exit conditions."""
        
        # Convert pandas Series to CuPy arrays if needed
        long_entry_gpu = self._to_gpu_bool(long_entry)
        long_exit_gpu = self._to_gpu_bool(long_exit)
        short_entry_gpu = self._to_gpu_bool(short_entry)
        short_exit_gpu = self._to_gpu_bool(short_exit)
        
        if (self.market_side == 'long') & (cp.sum(long_entry_gpu) > 0):
            # Use GPU select operation
            signals_gpu = cp.select(
                [long_entry_gpu, long_exit_gpu], 
                [1, -1], 
                default=0
            )
            signals = pd.Series(
                data=cp.asnumpy(signals_gpu),
                name=self.market_side,
                index=self._index
            )
            
        elif (self.market_side == 'short') & (cp.sum(short_entry_gpu) > 0):
            signals_gpu = cp.select(
                [short_entry_gpu, short_exit_gpu],
                [-1, 1],
                default=0
            )
            signals = pd.Series(
                data=cp.asnumpy(signals_gpu),
                name=self.market_side,
                index=self._index
            )
            
        elif (self.market_side == 'both') & (cp.sum(long_entry_gpu) > 0 and cp.sum(short_entry_gpu) > 0):
            _long_gpu = cp.select(
                [long_entry_gpu, (short_entry_gpu | long_exit_gpu)],
                [1, -1],
                default=0
            )
            _short_gpu = cp.select(
                [short_entry_gpu, (long_entry_gpu | short_exit_gpu)],
                [-1, 1],
                default=0
            )
            
            _long = pd.Series(
                data=cp.asnumpy(_long_gpu),
                name='long',
                index=self._index
            )
            _short = pd.Series(
                data=cp.asnumpy(_short_gpu),
                name='short',
                index=self._index
            )
            signals = pd.concat(objs=[_long, _short], axis=1)
            
        else:
            signals = pd.Series(0, index=self._index, name=self.market_side)

        return signals

    def _get_trades(
            self,
            signals: Union[pd.DataFrame, pd.Series]
        ) -> pd.DataFrame:
        """Process trading signals and calculate returns."""

        if isinstance(signals, pd.Series):
            if signals[signals != 0].empty:
                return pd.DataFrame()

            sig = signals[signals != 0]
            sig = sig.diff().fillna(sig.iloc[0])
            sig = sig[sig != 0]

            df_trades = pd.concat([self.data, signals], axis=1).loc[sig.index]

            trades = self._trades_gpu(
                df=self.data,
                df_trades=df_trades,
                market_side=self.market_side,
                commission=self.commission
            )

            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            # Calculate strategy returns on GPU
            self._calculate_strategy_returns_gpu(trades)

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

                mkt_trades = self._trades_gpu(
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
            
            trades = trades.groupby('ExitTime', as_index=False).agg({
                'EntryTime': 'first', 
                'ReturnPct': 'sum'
            })
            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            return trades

    def _trades_gpu(
            self,
            df: pd.DataFrame,
            df_trades: pd.DataFrame,
            market_side: str,
            commission: float,
            exit_last_entry: bool = True
        ) -> pd.DataFrame:
        """Calculate trades with GPU-accelerated return computation."""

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

        # Move prices to GPU for return calculation
        entry_prices_gpu = cp.array(df_entry['Close'].values, dtype=cp.float32)
        exit_prices_gpu = cp.array(df_exit['Close'].values, dtype=cp.float32)
        commission_gpu = cp.float32(commission)

        # Calculate returns on GPU
        if market_side == 'long':
            entry_commissioned = entry_prices_gpu * (1 + commission_gpu)
            exit_commissioned = exit_prices_gpu * (1 - commission_gpu)
            returns_gpu = (exit_commissioned - entry_commissioned) / entry_commissioned
        else:  # short
            entry_commissioned = entry_prices_gpu * (1 - commission_gpu)
            exit_commissioned = exit_prices_gpu * (1 + commission_gpu)
            returns_gpu = (entry_commissioned - exit_commissioned) / entry_commissioned

        # Handle NaN values on GPU
        returns_gpu = cp.nan_to_num(returns_gpu, nan=0.0)

        # Create trades DataFrame
        trades = pd.DataFrame({
            'EntryTime': df_entry.index.tolist(),
            'EntryPrice': df_entry['Close'].tolist(),
            'ExitTime': df_exit.index.tolist(),
            'ExitPrice': df_exit['Close'].tolist(),
            'ReturnPct': cp.asnumpy(returns_gpu)  # Convert back to CPU
        })

        return trades

    def _calculate_strategy_returns_gpu(self, trades: pd.DataFrame) -> None:
        """Calculate strategy returns on GPU for better performance."""
        
        # Calculate asset returns on GPU
        asset_returns_gpu = cp.diff(self._close_gpu) / self._close_gpu[:-1]
        asset_returns_gpu = cp.concatenate([cp.array([0.0]), asset_returns_gpu])
        
        # Initialize strategy returns on GPU
        strategy_returns_gpu = cp.zeros_like(asset_returns_gpu)
        
        # Create time array on GPU for fast lookups
        time_array = self._time
        
        # Mark in-market periods
        for _, row in trades.iterrows():
            entry_time = row['EntryTime']
            exit_time = row['ExitTime']
            
            # Find indices
            in_market_mask = (time_array >= entry_time) & (time_array <= exit_time)
            strategy_returns_gpu = cp.where(
                cp.array(in_market_mask),
                asset_returns_gpu,
                strategy_returns_gpu
            )
        
        # Calculate cumulative returns on GPU
        cumulative_returns_gpu = cp.cumprod(1 + strategy_returns_gpu) - 1
        
        # Add to dataframe (convert back to CPU)
        self.data['AssetReturns'] = cp.asnumpy(asset_returns_gpu)
        self.data['StrategyReturns'] = cp.asnumpy(strategy_returns_gpu)
        self.data['CumulativeStrategyReturns'] = cp.asnumpy(cumulative_returns_gpu)

    def _to_gpu_bool(self, arr: Union[pd.Series, cp.ndarray, np.ndarray, bool]) -> cp.ndarray:
        """Convert various input types to GPU boolean array."""
        
        if isinstance(arr, bool):
            return cp.full(len(self._close_gpu), arr, dtype=cp.bool_)
        elif isinstance(arr, pd.Series):
            return cp.array(arr.values, dtype=cp.bool_)
        elif isinstance(arr, np.ndarray):
            return cp.array(arr, dtype=cp.bool_)
        elif isinstance(arr, cp.ndarray):
            return arr.astype(cp.bool_)
        else:
            return cp.full(len(self._close_gpu), False, dtype=cp.bool_)

    def run(self) -> tuple:
        """Run the strategy and return trades and signals."""
        
        self.on_start()

        signals = self._get_signals(
            long_entry=self.long_entry,
            long_exit=self.long_exit,
            short_entry=self.short_entry,
            short_exit=self.short_exit
        )
        trades = self._get_trades(signals)

        return trades, signals
