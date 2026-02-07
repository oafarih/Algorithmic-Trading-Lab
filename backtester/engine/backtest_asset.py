from typing import Union

import pandas as pd

from backtester.data.split import WalkForwardSplit
from backtester.engine import TradeStatistics, OptimizationModels

class AssetBacktest:
    """AssetBacktest class to run strategies and optimizations"""

    def __init__(self, strategy) -> None:
        """Initialize the backtest with strategy and market side"""
        
        self.st = strategy

    def bt_strategy_run(self, data: pd.DataFrame, **kwargs) -> tuple:
        """Run the backtest strategy on the provided data"""

        st = self.st(data=data, **kwargs)
        trades, _ = st.run()
        if trades.empty:
            return pd.DataFrame(), pd.Series()
        stats, evolution = TradeStatistics(trades=trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        return trades, stats, evolution

    def bt_strategy_optimize(self, data: pd.DataFrame, objective: str, optimizer: str, **kwargs) -> tuple:
        """Run the strategy optimization on the provided data"""

        strategy_kwargs = kwargs.get('strategy_kwargs', {})
        optimizer_kwargs = kwargs.get('optimizer_kwargs', {})

        opt = OptimizationModels(strategy=self.st, **strategy_kwargs)

        if optimizer == 'genetic_algorithm':
            opt_kwargs = opt.opt_genetic_algorithm(data, objective, **optimizer_kwargs)

        return opt_kwargs

    def ft_run(
            self,
            data: pd.DataFrame,
            mode: str,
            objective: str,
            optimizer: str,
            train_idx: Union[pd.DatetimeIndex, list],
            test_idx: Union[pd.DatetimeIndex, list],
            **kwargs
        ) -> tuple:

        train = data.loc[train_idx]
        test = data.loc[test_idx]

        opt_kwargs = self.bt_strategy_optimize(data=train, objective=objective, optimizer=optimizer, **kwargs)

        if mode == 'continuous':
            st = self.st(data=test, **opt_kwargs)
            trades_test, signal_test = st.run()
            stats_test, _ = TradeStatistics(trades=trades_test, df=test, market_side=st.market_side, commission=st.commission).bt_stats()
            return signal_test, stats_test, opt_kwargs
        
        elif mode == 'sequential':
            trades_test, stats_test, _ = self.bt_strategy_run(test, **opt_kwargs)
            return trades_test, stats_test, opt_kwargs

    def ft_optimize(
            self,
            data: pd.DataFrame,
            mode: str,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> tuple:
        """Run the walk-forward optimization on the provided data"""

        split_kwargs = kwargs.get('split_kwargs', {})
        ft_trades, ft_stats, ft_signal, ft_kwargs = [], [], [], []
        ts_split = WalkForwardSplit(df=data, **split_kwargs)

        for train_idx, test_idx in ts_split:

            ft_results = self.ft_run(
                data=data,
                mode=mode,
                objective=objective,
                optimizer=optimizer,
                train_idx=train_idx,
                test_idx=test_idx,
                **kwargs
            )

            if mode == 'continuous':
                signal_test, stats_test, opt_kwargs = ft_results
                ft_signal.append(signal_test)
            
            elif mode == 'sequential':
                trades_test, stats_test, opt_kwargs = ft_results
                ft_trades.append(trades_test)
            
            ft_stats.append(stats_test)
            ft_kwargs.append(opt_kwargs)
        
        st = self.st(data=data)

        if mode == 'continuous':
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
            signal = pd.concat(ft_signal, axis=0).fillna(0).sort_index().rename(st.market_side) if ft_signal else pd.Series()
            trades = st._get_trades(signals=signal)
            stats, evolution = TradeStatistics(trades=trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        
        elif mode == 'sequential':
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
            trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
            stats, evolution = TradeStatistics(trades=trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        
        return trades, stats, evolution, stats_opt, opt_kwargs
