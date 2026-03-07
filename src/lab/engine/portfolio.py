from typing import Any, Dict, Tuple, Type, Union

import pandas as pd

from lab.data.split import WalkForwardSplit
from lab.engine.statistics import TradeStatistics
from lab.engine.optimizers import OptimizationModels
from lab.strategy.blueprint import StrategyBase, StrategyVectBase

class PortfolioTest:
    """PortfolioTest class to run strategies and optimizations"""

    def __init__(self, strategy: Type[Union[StrategyBase, StrategyVectBase]]) -> None:
        """
        Initialize the portfolio test with a strategy class.

        Parameters
        ----------
        strategy : Type[Union[StrategyBase, StrategyVectBase]]
            Strategy class to run on each asset.
        """
        
        self.st = strategy

    def bt_strategy_run(self, data: Dict, **kwargs: Any) -> Union[Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        Run the strategy backtest on each asset in the data dict.

        Parameters
        ----------
        data : Dict
            Map of asset name to OHLCV DataFrame.
        **kwargs
            Passed to the strategy constructor.

        Returns
        -------
        Union[Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]
            (stats, evolution, assets_trades, assets_stats, assets_evolution) or 6 elements when no trades.
        """

        assets_trades = []
        assets_stats = {}
        assets_evolution = []

        for asset, df in data.items():
            st = self.st(data=df, **kwargs)
            trades, _ = st.run()
            if not trades.empty:
                stats, evolution = TradeStatistics(trades=trades, df=df, market_side=st.market_side, commission=st.commission).bt_stats()
                trades['Asset'] = asset
                evolution['Asset'] = asset

                assets_trades.append(trades)
                assets_stats[asset] = stats
                assets_evolution.append(evolution)

        assets_trades = pd.concat(assets_trades, axis=0).reset_index(drop=True) if len(assets_trades) > 0 else pd.DataFrame()
        assets_stats = pd.DataFrame(assets_stats).T.reset_index().rename(columns={'index': 'Asset'}) if assets_stats else pd.DataFrame()
        assets_evolution = pd.concat(assets_evolution, axis=0).reset_index(drop=True) if len(assets_evolution) > 0 else pd.DataFrame()
        
        if assets_trades.empty:
            return pd.Series(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        stats, evolution = TradeStatistics(trades=assets_trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        return stats, evolution, assets_trades, assets_stats, assets_evolution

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
        Run a forward test on one train/test split for the portfolio.

        Parameters
        ----------
        data : pd.DataFrame
            Full OHLCV dataset for the asset.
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
            
            stats_test, _ = TradeStatistics(trades=trades_test, df=test, market_side=st.market_side, commission=st.commission).bt_stats()
            return signal_test, stats_test, opt_kwargs
        
        elif mode == 'sequential':
            st = self.st(data=test, **opt_kwargs)
            trades_test, _ = st.run()
            
            test = test.loc[test_idx]
            trades_test = trades_test.loc[trades_test['EntryTime'] >= min(test_idx)]
            
            stats_test, _ = TradeStatistics(trades=trades_test, df=test, market_side=st.market_side, commission=st.commission).bt_stats()
            return trades_test, stats_test, opt_kwargs

    def ft_optimize(
            self,
            data: Dict,
            mode: str,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run walk-forward optimization over multiple train/test splits for the portfolio.

        Parameters
        ----------
        data : Dict
            Map of asset name to OHLCV DataFrame.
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
        pf_trades, pf_stats, pf_evolution, pf_stats_opt, pf_opt_kwargs = [], [], [], [], []

        for asset, df in data.items():

            ft_trades, ft_stats, ft_signal, ft_kwargs = [], [], [], []
            ts_split = WalkForwardSplit(df=df, **split_kwargs)

            for train_idx, test_idx in ts_split:

                ft_results = self.ft_run(
                    data=df,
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
            
            st = self.st(data=df)

            if mode == 'continuous':
                stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
                opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
                signal = pd.concat(ft_signal, axis=0).fillna(0).sort_index().rename(st.market_side) if ft_signal else pd.Series()
                trades = st._get_trades(signals=signal)
                stats, evolution = TradeStatistics(trades=trades, df=df, market_side=st.market_side, commission=st.commission).bt_stats()
            
            elif mode == 'sequential':
                stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
                opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
                trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
                stats, evolution = TradeStatistics(trades=trades, df=df, market_side=st.market_side, commission=st.commission).bt_stats()
            
            trades['Asset'] = asset
            stats['Asset'] = asset
            evolution['Asset'] = asset
            stats_opt['Asset'] = asset
            opt_kwargs['Asset'] = asset
            
            pf_trades.append(trades)
            pf_stats.append(stats)
            pf_evolution.append(evolution)
            pf_stats_opt.append(stats_opt)
            pf_opt_kwargs.append(opt_kwargs)
        
        pf_trades = pd.concat(pf_trades, axis=0, ignore_index=True)
        pf_stats = pd.concat(pf_stats, axis=1, ignore_index=True).T
        pf_evolution = pd.concat(pf_evolution, axis=0, ignore_index=True)
        pf_stats_opt = pd.concat(pf_stats_opt, axis=0, ignore_index=True)
        pf_opt_kwargs = pd.concat(pf_opt_kwargs, axis=0, ignore_index=True)

        stats, evolution = TradeStatistics(trades=pf_trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        return stats, evolution, pf_trades, pf_stats, pf_evolution, pf_stats_opt, pf_opt_kwargs
