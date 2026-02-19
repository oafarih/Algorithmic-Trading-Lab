from typing import Dict, Union

import pandas as pd

from backtester.data.split import WalkForwardSplit
from backtester.engine import TradeStatistics, OptimizationModels

class PortfolioBacktest:
    """PortfolioBacktest class to run strategies and optimizations"""

    def __init__(self, strategy) -> None:
        """Initialize the backtest with strategy and market side"""
        
        self.st = strategy

    def bt_strategy_run(self, data: Dict, **kwargs) -> tuple:
        """Run the backtest strategy on the provided data"""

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
            return pd.DataFrame(), pd.Series(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        stats, evolution = TradeStatistics(trades=assets_trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        return stats, evolution, assets_trades, assets_stats, assets_evolution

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
            data: Dict,
            mode: str,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> tuple:
        """Run the walk-forward optimization on the provided data"""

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
