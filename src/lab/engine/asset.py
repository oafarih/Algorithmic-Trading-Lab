from typing import Any, Dict, Tuple, Type, Union

import pandas as pd

from lab.data.split import WalkForwardSplit
from lab.engine.statistics import TradeStatistics
from lab.engine.optimizers import OptimizationModels
from lab.strategy.blueprint import StrategyBase, StrategyVectBase

class AssetTest:
    """AssetTest class to run strategies and optimizations"""

    def __init__(self, strategy: Type[Union[StrategyBase, StrategyVectBase]]) -> None:
        """
        Initialize the single-asset test with a strategy class.

        Parameters
        ----------
        strategy : Type[Union[StrategyBase, StrategyVectBase]]
            Strategy class to run (e.g. SwingStrategyVect).
        """
        
        self.st = strategy

    def bt_strategy_run(self, data: pd.DataFrame, **kwargs: Any) -> Union[Tuple[pd.DataFrame, pd.Series], Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
        """
        Run the strategy backtest on the provided data.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data.
        **kwargs
            Passed to the strategy constructor.

        Returns
        -------
        Union[Tuple[pd.DataFrame, pd.Series], Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]
            (trades, stats, evolution) or (empty DataFrame, empty Series) if no trades.
        """
        st = self.st(data=data, **kwargs)
        trades, _ = st.run()
        if trades.empty:
            return pd.DataFrame(), pd.Series(), pd.DataFrame()
        stats, evolution = TradeStatistics(
            trades=trades, df=data, market_side=st.market_side, commission=st.commission
        ).bt_stats()
        return trades, stats, evolution

    def bt_strategy_optimize(self, data: pd.DataFrame, objective: str, optimizer: str, **kwargs: Any) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Run parameter optimization on the strategy.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for optimization.
        objective : str
            Objective to maximize (e.g. 'Returns_MaxDrawdown').
        optimizer : str
            Optimizer name (e.g. 'tpe').
        **kwargs
            strategy_kwargs and optimizer_kwargs.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters dict and DataFrame of all trial results.
        """
        strategy_kwargs = kwargs.get('strategy_kwargs', {})
        optimizer_kwargs = kwargs.get('optimizer_kwargs', {})

        opt = OptimizationModels(strategy=self.st, **strategy_kwargs)

        if optimizer == 'tpe':
            opt_kwargs, trials_df = opt.opt_tpe(data, objective, **optimizer_kwargs)
        elif optimizer == 'tpe_pruning':
            opt_kwargs, trials_df = opt.opt_tpe_with_pruning(data, objective, **optimizer_kwargs)
        elif optimizer == 'cmaes':
            opt_kwargs, trials_df = opt.opt_cmaes(data, objective, **optimizer_kwargs)
        elif optimizer == 'qmc':
            opt_kwargs, trials_df = opt.opt_qmc(data, objective, **optimizer_kwargs)
        elif optimizer == 'random':
            opt_kwargs, trials_df = opt.opt_random(data, objective, **optimizer_kwargs)
        elif optimizer == 'grid':
            opt_kwargs, trials_df = opt.opt_grid(data, objective, **optimizer_kwargs)
        elif optimizer == 'bruteforce':
            opt_kwargs, trials_df = opt.opt_bruteforce(data, objective, **optimizer_kwargs)

        return opt_kwargs, trials_df

    def ft_run(
            self,
            data: pd.DataFrame,
            mode: str,
            objective: str,
            optimizer: str,
            train_idx: Union[pd.DatetimeIndex, list],
            test_idx: Union[pd.DatetimeIndex, list],
            **kwargs
        ) -> Union[Tuple[pd.Series, pd.Series, Dict[str, Any]], Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]]:
        """
        Run a forward test on one train/test split.

        Parameters
        ----------
        data : pd.DataFrame
            Full OHLCV dataset.
        mode : str
            'continuous' or 'sequential' forward-test mode.
        objective : str
            Optimization objective (e.g. 'Returns_MaxDrawdown').
        optimizer : str
            Optimizer name (e.g. 'genetic_algorithm').
        train_idx : Union[pd.DatetimeIndex, list]
            Index or list of timestamps for training window.
        test_idx : Union[pd.DatetimeIndex, list]
            Index or list of timestamps for test window.
        **kwargs
            Passed to strategy and optimizer (e.g. strategy_kwargs, optimizer_kwargs).

        Returns
        -------
        Union[Tuple[pd.Series, pd.Series, Dict[str, Any]], Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]]
            If mode is 'continuous': (signal_test, stats_test, opt_kwargs).
            If mode is 'sequential': (trades_test, stats_test, opt_kwargs).
        """
        train = data.loc[train_idx]
        test = data.loc[list(train_idx)+list(test_idx)]

        opt_kwargs, _ = self.bt_strategy_optimize(data=train, objective=objective, optimizer=optimizer, **kwargs)

        if mode == 'continuous':
            st = self.st(data=test, **opt_kwargs)
            trades_test, signal_test = st.run()
            
            test = test.loc[test_idx]
            trades_test = trades_test.loc[trades_test['EntryTime'] >= min(test_idx)]
            signal_test = signal_test.loc[test_idx]
            
            stats_test, _ = TradeStatistics(
                trades=trades_test, df=test, market_side=st.market_side, commission=st.commission
            ).bt_stats()
            return signal_test, stats_test, opt_kwargs
        
        elif mode == 'sequential':
            st = self.st(data=test, **opt_kwargs)
            trades_test, _ = st.run()
            
            test = test.loc[test_idx]
            trades_test = trades_test.loc[trades_test['EntryTime'] >= min(test_idx)]
            
            stats_test, _ = TradeStatistics(
                trades=trades_test, df=test, market_side=st.market_side, commission=st.commission
            ).bt_stats()
            return trades_test, stats_test, opt_kwargs

    def ft_optimize(
            self,
            data: pd.DataFrame,
            mode: str,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run walk-forward optimization over multiple train/test splits.

        Parameters
        ----------
        data : pd.DataFrame
            Full OHLCV dataset.
        mode : str
            'continuous' or 'sequential'.
        objective : str
            Optimization objective.
        optimizer : str
            Optimizer name.
        **kwargs
            split_kwargs, strategy_kwargs, optimizer_kwargs.

        Returns
        -------
        Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (trades, stats, evolution, stats_opt, opt_kwargs).
        """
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
            stats, evolution = TradeStatistics(
                trades=trades, df=data, market_side=st.market_side, commission=st.commission
            ).bt_stats()
        
        elif mode == 'sequential':
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
            trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
            stats, evolution = TradeStatistics(
                trades=trades, df=data, market_side=st.market_side, commission=st.commission
            ).bt_stats()
        
        return trades, stats, evolution, stats_opt, opt_kwargs
