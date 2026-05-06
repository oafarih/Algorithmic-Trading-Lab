import pandas as pd

from lab.data.split import WalkForwardSplit
from lab.engine.statistics import TradeStatistics
from lab.engine.optimizers import OptimizationModels
from lab.engine.blueprint import SequentialBlueprint, VectorizedBlueprint

class AssetTest:
    """AssetTest class to run strategies and optimizations"""

    def __init__(
            self,
            strategy: type[SequentialBlueprint | VectorizedBlueprint],
            market_side: str,
            commission: float = 0.0,
            position_size: float = 1.0,
            leverage: float = 1.0,
            equity: float = 10000.0
        ) -> None:
        """
        Initialize the single-asset test with a strategy class.

        Parameters
        ----------
        strategy : type[SequentialBlueprint | VectorizedBlueprint]
            Strategy class to run.
        """
        
        self.st = strategy
        self.market_side = market_side
        self.commission = commission
        self.position_size = position_size
        self.leverage = leverage
        self.equity = equity

        self.run_kwargs = {
            "market_side": self.market_side,
            "commission": self.commission
        }
        if issubclass(self.st, SequentialBlueprint):
            self.run_kwargs["position_size"] = self.position_size
            self.run_kwargs["leverage"] = self.leverage
            self.run_kwargs["equity"] = self.equity

    def bt_strategy_run(
            self,
            data: pd.DataFrame,
            **kwargs
        ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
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
        tuple[pd.DataFrame, pd.Series, pd.DataFrame]
            (trades, stats, evolution); empty backtest returns empty DataFrame, Series, DataFrame.
        """
        st = self.st(data=data, **kwargs)
        trades, _ = st.run(**self.run_kwargs)
        if trades.empty:
            return pd.DataFrame(), pd.Series(), pd.DataFrame()
        stats, evolution = TradeStatistics(
            trades=trades, df=data, market_side=self.market_side, commission=self.commission
        ).bt_stats()
        return trades, stats, evolution

    def bt_strategy_optimize(
            self,
            data: pd.DataFrame,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> tuple[dict, pd.DataFrame]:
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
        tuple[dict, pd.DataFrame]
            Best parameters dict and DataFrame of all trial results.
        """
        strategy_kwargs = kwargs.get('strategy_kwargs', {})
        optimizer_kwargs = kwargs.get('optimizer_kwargs', {})

        opt = OptimizationModels(strategy=self.st, **self.run_kwargs, **strategy_kwargs)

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
            objective: str,
            optimizer: str,
            train_idx: pd.DatetimeIndex | list,
            test_idx: pd.DatetimeIndex | list,
            **kwargs
        ) -> tuple[pd.Series, pd.Series, dict] | tuple[pd.DataFrame, pd.Series, dict]:
        """
        Run a forward test on one train/test split.

        Parameters
        ----------
        data : pd.DataFrame
            Full OHLCV dataset.
        objective : str
            Optimization objective (e.g. 'Returns_MaxDrawdown').
        optimizer : str
            Optimizer name (e.g. 'genetic_algorithm').
        train_idx : pd.DatetimeIndex | list
            Index or list of timestamps for training window.
        test_idx : pd.DatetimeIndex | list
            Index or list of timestamps for test window.
        **kwargs
            Passed to strategy and optimizer (e.g. strategy_kwargs, optimizer_kwargs).

        Returns
        -------
        tuple[pd.Series, pd.Series, dict] | tuple[pd.DataFrame, pd.Series, dict]
            If strategy is VectorizedBlueprint: (signal_test, stats_test, opt_kwargs).
            If strategy is SequentialBlueprint: (trades_test, stats_test, opt_kwargs).
        """
        train = data.loc[train_idx]
        test = data.loc[list(train_idx)+list(test_idx)]

        opt_kwargs, _ = self.bt_strategy_optimize(data=train, objective=objective, optimizer=optimizer, **kwargs)

        if issubclass(self.st, VectorizedBlueprint):
            st = self.st(data=test, **opt_kwargs)
            trades_test, signal_test = st.run(**self.run_kwargs)
            
            test = test.loc[test_idx]
            trades_test = trades_test.loc[trades_test['EntryTime'] >= min(test_idx)]
            signal_test = signal_test.loc[test_idx]
            
            stats_test, _ = TradeStatistics(
                trades=trades_test, df=test, market_side=self.market_side, commission=self.commission
            ).bt_stats()
            return signal_test, stats_test, opt_kwargs
        
        elif issubclass(self.st, SequentialBlueprint):
            st = self.st(data=test, **opt_kwargs)
            trades_test, _ = st.run(**self.run_kwargs)
            
            test = test.loc[test_idx]
            trades_test = trades_test.loc[trades_test['EntryTime'] >= min(test_idx)]
            
            stats_test, _ = TradeStatistics(
                trades=trades_test, df=test, market_side=self.market_side, commission=self.commission
            ).bt_stats()
            return trades_test, stats_test, opt_kwargs

    def ft_optimize(
            self,
            data: pd.DataFrame,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run walk-forward optimization over multiple train/test splits.

        Parameters
        ----------
        data : pd.DataFrame
            Full OHLCV dataset.
        objective : str
            Optimization objective.
        optimizer : str
            Optimizer name.
        **kwargs
            split_kwargs, strategy_kwargs, optimizer_kwargs.

        Returns
        -------
        tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (trades, stats, evolution, stats_opt, opt_kwargs).
        """
        split_kwargs = kwargs.get('split_kwargs', {})
        ft_trades, ft_stats, ft_signal, ft_kwargs = [], [], [], []
        ts_split = WalkForwardSplit(df=data, **split_kwargs)

        for train_idx, test_idx in ts_split:

            ft_results = self.ft_run(
                data=data,
                objective=objective,
                optimizer=optimizer,
                train_idx=train_idx,
                test_idx=test_idx,
                **kwargs
            )

            if issubclass(self.st, VectorizedBlueprint):
                signal_test, stats_test, opt_kwargs = ft_results
                ft_signal.append(signal_test)
            
            elif issubclass(self.st, SequentialBlueprint):
                trades_test, stats_test, opt_kwargs = ft_results
                ft_trades.append(trades_test)
            
            ft_stats.append(stats_test)
            ft_kwargs.append(opt_kwargs)
        
        if issubclass(self.st, VectorizedBlueprint):
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
            signal = pd.concat(ft_signal, axis=0).fillna(0).sort_index().rename(self.market_side) if ft_signal else pd.Series()
            trades = self.st(data=data)._get_trades(market_side=self.market_side, commission=self.commission, signals=signal)
            stats, evolution = TradeStatistics(
                trades=trades, df=data, market_side=self.market_side, commission=self.commission
            ).bt_stats()
        
        elif issubclass(self.st, SequentialBlueprint):
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
            trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
            stats, evolution = TradeStatistics(
                trades=trades, df=data, market_side=self.market_side, commission=self.commission
            ).bt_stats()
        
        return trades, stats, evolution, stats_opt, opt_kwargs

class PortfolioTest:
    """PortfolioTest class to run strategies and optimizations"""

    def __init__(
            self,
            strategy: type[SequentialBlueprint | VectorizedBlueprint],
            market_side: str,
            commission: float = 0.0,
            position_size: float = 1.0,
            leverage: float = 1.0,
            equity: float = 10000.0
        ) -> None:
        """
        Initialize the portfolio test with a strategy class.

        Parameters
        ----------
        strategy : type[SequentialBlueprint | VectorizedBlueprint]
            Strategy class to run on each asset.
        """
        
        self.st = strategy
        self.market_side = market_side
        self.commission = commission
        self.position_size = position_size
        self.leverage = leverage
        self.equity = equity

        self.run_kwargs = {
            "market_side": self.market_side,
            "commission": self.commission
        }
        if issubclass(self.st, SequentialBlueprint):
            self.run_kwargs["position_size"] = self.position_size
            self.run_kwargs["leverage"] = self.leverage
            self.run_kwargs["equity"] = self.equity

    def bt_strategy_run(
            self,
            data: dict,
            **kwargs
        ) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | tuple[
            pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame
        ]:
        """
        Run the strategy backtest on each asset in the data dict.

        Parameters
        ----------
        data : dict
            Map of asset name to OHLCV DataFrame.
        **kwargs
            Passed to the strategy constructor.

        Returns
        -------
        tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (stats, evolution, assets_trades, assets_stats, assets_evolution); empty branch uses Series first.
        """

        assets_trades = []
        assets_stats = {}
        assets_evolution = []

        for asset, df in data.items():
            trades, stats, evolution = AssetTest(self.st, **self.run_kwargs).bt_strategy_run(df, **kwargs.get(asset, {}))
            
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

        stats, evolution = TradeStatistics(trades=assets_trades, df=data, market_side=self.market_side, commission=self.commission).bt_stats()
        return stats, evolution, assets_trades, assets_stats, assets_evolution

    def bt_strategy_optimize(
            self,
            data: dict,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> tuple[dict, pd.DataFrame]:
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
        tuple[dict, pd.DataFrame]
            Best parameters dict and DataFrame of all trial results.
        """
        assets_kwargs = {}
        assets_trials = []

        for asset, df in data.items():
            opt_kwargs, trials_df = AssetTest(self.st, **self.run_kwargs).bt_strategy_optimize(
                data=df,
                objective=objective,
                optimizer=optimizer,
                **kwargs
            )
            assets_kwargs[asset] = opt_kwargs
            trials_df['Asset'] = asset
            assets_trials.append(trials_df)

        trials_df = pd.concat(assets_trials, axis=0, ignore_index=True) if len(assets_trials) > 0 else pd.DataFrame()
        return assets_kwargs, trials_df

    def ft_optimize(
            self,
            data: dict,
            objective: str,
            optimizer: str,
            **kwargs
        ) -> tuple[
            pd.Series,
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
        ]:
        """
        Run walk-forward optimization over multiple train/test splits for the portfolio.

        Parameters
        ----------
        data : dict
            Map of asset name to OHLCV DataFrame.
        objective : str
            Optimization objective.
        optimizer : str
            Optimizer name.
        **kwargs
            split_kwargs, strategy_kwargs, optimizer_kwargs.

        Returns
        -------
        tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (stats, evolution, pf_trades, pf_stats, pf_evolution, pf_stats_opt, pf_opt_kwargs).
        """
        split_kwargs = kwargs.get('split_kwargs', {})
        pf_trades, pf_stats, pf_evolution, pf_stats_opt, pf_opt_kwargs = [], [], [], [], []

        for asset, df in data.items():

            ft_trades, ft_stats, ft_signal, ft_kwargs = [], [], [], []
            ts_split = WalkForwardSplit(df=df, **split_kwargs)

            for train_idx, test_idx in ts_split:

                ft_results = AssetTest(self.st, **self.run_kwargs).ft_run(
                    data=df,
                    objective=objective,
                    optimizer=optimizer,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    **kwargs
                )

                if issubclass(self.st, VectorizedBlueprint):
                    signal_test, stats_test, opt_kwargs = ft_results
                    ft_signal.append(signal_test)
                
                elif issubclass(self.st, SequentialBlueprint):
                    trades_test, stats_test, opt_kwargs = ft_results
                    ft_trades.append(trades_test)
                
                ft_stats.append(stats_test)
                ft_kwargs.append(opt_kwargs)
            
            if issubclass(self.st, VectorizedBlueprint):
                stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
                opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
                signal = pd.concat(ft_signal, axis=0).fillna(0).sort_index().rename(self.market_side) if ft_signal else pd.Series()
                trades = self.st(data=df)._get_trades(market_side=self.market_side, commission=self.commission, signals=signal)
                stats, evolution = TradeStatistics(trades=trades, df=df, market_side=self.market_side, commission=self.commission).bt_stats()
            
            elif issubclass(self.st, SequentialBlueprint):
                stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
                opt_kwargs = pd.DataFrame(ft_kwargs) if ft_kwargs else pd.DataFrame()
                trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
                stats, evolution = TradeStatistics(trades=trades, df=df, market_side=self.market_side, commission=self.commission).bt_stats()
            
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

        return pf_trades, pf_stats, pf_evolution, pf_stats_opt, pf_opt_kwargs
