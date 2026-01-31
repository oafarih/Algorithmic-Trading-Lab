from typing import Union

import pandas as pd

from backtester.data.split import WalkForwardSplit
from backtester.engine import TradeStatistics, OptimizationModels

class Backtest:
    """Backtest class to run strategies and optimizations"""

    def __init__(self, strategy, **kwargs) -> None:
        """Initialize the backtest with strategy and market side"""
        
        self.st = strategy
        self.kwargs = kwargs

    def bt_strategy_run(self, data: pd.DataFrame, **kwargs) -> tuple:
        """Run the backtest strategy on the provided data"""

        trades, _ = self.st(data=data, **kwargs).run()
        if trades.empty:
            return pd.DataFrame(), pd.Series()
        stats = TradeStatistics(trades=trades, df=data, market_side=self.st.market_side, commission=self.st.commission).bt_stats()
        return trades, stats

    def bt_strategy_optimize(self, data: pd.DataFrame, objective: str, optimizer: str, **kwargs) -> tuple:
        """Run the strategy optimization using genetic algorithm"""

        opt = OptimizationModels(strategy=self.st)

        if optimizer == 'genetic_algorithm':
            opt_kwargs = opt.opt_genetic_algorithm(data, objective, **kwargs)

        trades, stats = self.bt_strategy_run(data=data, **opt_kwargs)
        stats['Objective'] = opt.fn_objective(stats, objective)
        return trades, stats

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

        _, _, opt = self.bt_strategy_optimize(data=train, objective=objective, optimizer=optimizer, **kwargs)
        opt_kwargs = dict(zip(list(self.kwargs.keys()), list(opt.best_solution()[0])))

        if mode == 'continuous':
            trades_test, signal_test = self.st(data=test, **opt_kwargs).run()
            stats_test = TradeStatistics(trades=trades_test, df=test, market_side=self.st.market_side, commission=self.st.commission).bt_stats()
            return signal_test, stats_test, opt_kwargs
        
        elif mode == 'sequential':
            trades_test, stats_test = self.bt_strategy_run(test, **opt_kwargs)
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

        ft_trades, ft_stats, ft_signal, ft_kwargs = [], [], [], []
        ts_split = WalkForwardSplit(df=data, **kwargs)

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
        
        if mode == 'continuous':
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs)
            st = self.st(data=data)
            signal = pd.concat(ft_signal, axis=0).fillna(0).sort_index().rename(st.market_side)
            trades = st._get_trades(signals=signal)
            stats = TradeStatistics(trades=trades, df=data, market_side=self.st.market_side, commission=self.st.commission).bt_stats()
        
        elif mode == 'sequential':
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs)
            trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
            stats = TradeStatistics(trades=trades, df=data, market_side=self.st.market_side, commission=self.st.commission).bt_stats()
        
        return trades, stats, stats_opt, opt_kwargs
