from typing import Union

import pandas as pd
import numpy as np
import pygad

from backtester.strategy import StrategyBase, StrategyVectBase
from backtester.data.split import WalkForwardSplit

class Backtest:
    """Backtest class to run strategies and optimizations"""

    def __init__(self, strategy: Union[StrategyBase, StrategyVectBase], **kwargs) -> None:
        """Initialize the backtest with strategy and market side"""
        self.st = strategy
        self.kwargs = kwargs

    def bt_strategy_run(self, data: Union[pd.DataFrame, dict], **kwargs) -> tuple:
        """Run the backtest strategy on the provided data"""

        if isinstance(data, pd.DataFrame):

            trades, _ = self.st(data=data, **kwargs).run()
            if trades.empty:
                return pd.DataFrame(), pd.Series()
            stats = self.bt_stats(trades=trades, df=data)
            return trades, stats

        elif isinstance(data, dict):

            assets_trades = []
            assets_stats = {}

            for asset, df in data.items():
                trades, _ = self.st(data=df, **kwargs).run()
                if not trades.empty:
                    trades['Asset'] = asset
                    assets_trades.append(trades)
                    assets_stats[asset] = self.bt_stats(trades=trades, df=df)

            assets_trades = pd.concat(assets_trades, axis=0).reset_index(drop=True) if len(assets_trades) > 0 else pd.DataFrame()
            assets_stats = pd.DataFrame(assets_stats).T.reset_index().rename(columns={'index': 'Asset'}) if assets_stats else pd.DataFrame()
            if assets_trades.empty or assets_stats.empty:
                return pd.DataFrame(), pd.Series(), pd.DataFrame(), pd.DataFrame()

            trades = assets_trades.copy()
            trades['ReturnPct'] = trades['ReturnPct'] * (1 / len(data))
            trades = trades.groupby('ExitTime', as_index=False).agg({'EntryTime': 'first', 'ReturnPct': 'sum'})
            trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            stats = self.bt_stats(trades=trades, df=data)
            return trades, stats, assets_trades, assets_stats

    def bt_portfolio_run(self, data: dict, assets_trades: pd.DataFrame, weights: Union[pd.Series, list, None] = None) -> tuple:
        """Run the portfolio backtest and return portfolio statistics"""

        if assets_trades.empty:
            return pd.DataFrame(), pd.Series(), pd.Series()

        trades = assets_trades.sort_values('ExitTime', ascending=True).copy()
        assets = trades['Asset'].unique()

        if (weights is None)\
        or (isinstance(weights, pd.Series) and weights.empty)\
        or (isinstance(weights, list) and (not weights or len(weights) != len(assets) or sum(weights) == 0)):
            weights = pd.Series(1 / len(assets), index=assets)

        elif isinstance(weights, list):
            weights = pd.Series(weights, index=assets)
            if sum(weights) < 1 or sum(weights) > 1:
                weights = weights / sum(weights)

        trades['Weight'] = trades['Asset'].map(weights)
        trades['ReturnPct'] = trades['ReturnPct'] * trades['Weight']
        trades = trades.loc[trades['ReturnPct'] != 0]\
                        .groupby('ExitTime', as_index=False)\
                        .agg({'EntryTime': 'first', 'ReturnPct': 'sum'})
        trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

        stats = self.bt_stats(trades=trades, df=data)

        return trades, stats, weights

    def bt_strategy_optimize(self, data: Union[pd.DataFrame, dict], objective: str = 'Returns_MaxDrawdown_Ratio', **kwargs) -> tuple:
        """Run the strategy optimization using genetic algorithm"""

        attributes = [('_opt_data', data), ('_opt_objective', objective)]

        for name, attr in attributes:
            setattr(self, name, attr)

        ga_instance = pygad.GA(fitness_func=self.st_fitness_func, **kwargs)
        ga_instance.run()

        for name, _ in attributes:
            delattr(self, name)

        opt_kwargs = dict(zip(list(self.kwargs.keys()), list(ga_instance.best_solution()[0])))

        if isinstance(data, pd.DataFrame):
            trades, stats = self.bt_strategy_run(data=data, **opt_kwargs)
            stats['Objective'] = self.fn_objective(stats, objective)
            return trades, stats, ga_instance

        elif isinstance(data, dict):
            trades, stats, assets_trades, assets_stats = self.bt_strategy_run(data=data, **opt_kwargs)
            stats['Objective'] = self.fn_objective(stats, objective)
            assets_stats['Objective'] = assets_stats.apply(lambda x: self.fn_objective(x, objective), axis=1)
            return trades, stats, assets_trades, assets_stats, ga_instance

    def bt_portfolio_optimize(self, data: dict, assets_trades: pd.DataFrame, objective: str = 'Returns_MaxDrawdown_Ratio', **kwargs) -> tuple:
        """Run the portfolio optimization using genetic algorithm"""

        attributes = [('_opt_data', data), ('_opt_assets_trades', assets_trades), ('_opt_objective', objective)]

        for name, attr in attributes:
            setattr(self, name, attr)

        n_assets = len(assets_trades['Asset'].unique())
        if kwargs.get('num_genes') != n_assets:
            kwargs['num_genes'] = n_assets
            kwargs['gene_space'] = [kwargs['gene_space'][0]] * n_assets
            kwargs['gene_type'] = [kwargs['gene_type'][0]] * n_assets

        ga_instance = pygad.GA(fitness_func=self.pf_fitness_func, **kwargs)
        ga_instance.run()

        for name, _ in attributes:
            delattr(self, name)

        opt_weights = list(ga_instance.best_solution()[0])
        trades, stats, weights = self.bt_portfolio_run(data=data, assets_trades=assets_trades, weights=opt_weights)
        stats['Objective'] = self.fn_objective(stats, objective)

        return trades, stats, weights, ga_instance

    def ft_run(
            self,
            data: Union[pd.DataFrame, dict],
            train_idx: Union[pd.DatetimeIndex, list],
            test_idx: Union[pd.DatetimeIndex, list],
            objective: str = 'Returns_MaxDrawdown_Ratio',
            portfolio: bool = False,
            **kwargs
        ) -> tuple:

        opt_st_kwargs = kwargs.get('opt_st_kwargs', {})
        opt_pf_kwargs = kwargs.get('opt_pf_kwargs', {})

        if isinstance(data, pd.DataFrame):

            train = data.loc[train_idx]
            test = data.loc[test_idx]

            _, _, opt = self.bt_strategy_optimize(data=train, objective=objective, **opt_st_kwargs)
            opt_kwargs = dict(zip(list(self.kwargs.keys()), list(opt.best_solution()[0])))

            trades_test, stats_test = self.bt_strategy_run(test, **opt_kwargs)
            return trades_test, stats_test, opt

        elif isinstance(data, dict):

            train, test = {}, {}
            for asset, df in data.items():
                train_idx_intersect = df.index.intersection(train_idx)
                test_idx_intersect = df.index.intersection(test_idx)

                n_train = len(train_idx_intersect)
                n_test = len(test_idx_intersect)

                if n_train >= n_test:
                    if n_train > 0 and n_test > 0:
                        train[asset] = df.loc[train_idx_intersect]
                        test[asset] = df.loc[test_idx_intersect]

            _, _, assets_trades_train, assets_stats_train, opt = self.bt_strategy_optimize(data=train, objective=objective, **opt_st_kwargs)
            opt_kwargs = dict(zip(list(self.kwargs.keys()), list(opt.best_solution()[0])))

            is_positive_returns = assets_stats_train['Returns'] > 0
            opt_assets = assets_stats_train.loc[is_positive_returns, 'Asset'].to_list()

            if portfolio:
                train = {asset: train[asset] for asset in opt_assets}
                assets_trades_train = assets_trades_train[assets_trades_train['Asset'].isin(opt_assets)].reset_index(drop=True)
                _, _, weights, _ = self.bt_portfolio_optimize(data=train, assets_trades=assets_trades_train, objective=objective, **opt_pf_kwargs)
                
                is_positive_weights = weights > 0
                opt_assets = weights.index[is_positive_weights].to_list()
                weights = weights[opt_assets]

            test = {asset: test[asset] for asset in opt_assets}
            trades_test, stats_test, assets_trades_test, assets_stats_test = self.bt_strategy_run(test, **opt_kwargs)

            if portfolio:
                trades_test, stats_test, _ = self.bt_portfolio_run(data=test, assets_trades=assets_trades_test, weights=weights)

            return trades_test, stats_test, assets_trades_test, assets_stats_test, opt

    def ft_optimize(
            self,
            data: Union[pd.DataFrame, dict],
            objective: str = 'Returns_MaxDrawdown_Ratio',
            portfolio: bool = False,
            **kwargs
        ) -> tuple:
        """Run the walk-forward optimization on the provided data"""

        opt_ts_kwargs = kwargs.get('opt_ts_kwargs', {})

        if isinstance(data, pd.DataFrame):
            ft_trades, ft_stats = [], []
            ts_split = WalkForwardSplit(df=data, **opt_ts_kwargs)

        elif isinstance(data, dict):
            ft_trades, ft_stats, ft_assets_trades, ft_assets_stats = [], [], [], []
            ts_split = WalkForwardSplit(df=max(data.values(), key=len), **opt_ts_kwargs)

        for train_idx, test_idx in ts_split:

            if isinstance(data, pd.DataFrame):

                trades, stats, _ = self.ft_run(
                    data=data,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    objective=objective,
                    portfolio=portfolio,
                    **kwargs
                )

                ft_trades.append(trades)
                ft_stats.append(stats)

            elif isinstance(data, dict):

                trades, stats, assets_trades, assets_stats, _ = self.ft_run(
                    data=data,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    objective=objective,
                    portfolio=portfolio,
                    **kwargs
                )

                ft_trades.append(trades)
                ft_stats.append(stats)
                ft_assets_trades.append(assets_trades)
                ft_assets_stats.append(assets_stats)

        if isinstance(data, pd.DataFrame):
            trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            stats = self.bt_stats(trades=trades, df=data)
            return trades, stats, stats_opt

        elif isinstance(data, dict):
            trades = pd.concat(ft_trades, axis=0, ignore_index=True) if ft_trades else pd.DataFrame()
            stats_opt = pd.concat(ft_stats, axis=1).T if ft_stats else pd.DataFrame()
            assets_trades = pd.concat(ft_assets_trades, axis=0, ignore_index=True) if ft_assets_trades else pd.DataFrame()
            assets_stats = pd.concat(ft_assets_stats, axis=0, ignore_index=True) if ft_assets_stats else pd.DataFrame()
            stats = self.bt_stats(trades=trades, df=data)
            return trades, stats, stats_opt, assets_trades, assets_stats

    def ft_runner(
            self,
            data: Union[pd.DataFrame, dict],
            train_idx: Union[pd.DatetimeIndex, list],
            test_idx: Union[pd.DatetimeIndex, list],
            objective: str = 'Returns_MaxDrawdown_Ratio',
            portfolio: bool = False,
            **kwargs
        ) -> tuple:
        """Run the walk-forward optimization and return trades and stats"""

        opt_st_kwargs = kwargs.get('opt_st_kwargs', {})
        opt_pf_kwargs = kwargs.get('opt_pf_kwargs', {})

        if isinstance(data, pd.DataFrame):

            train = data.loc[train_idx]
            test = data.loc[test_idx]

            _, _, opt = self.bt_strategy_optimize(data=train, objective=objective, **opt_st_kwargs)
            opt_kwargs = dict(zip(list(self.kwargs.keys()), list(opt.best_solution()[0])))

            _, signal = self.st(data=test, **opt_kwargs).run()

            return signal

        elif isinstance(data, dict):

            weight = pd.Series()
            train, test = {}, {}
            for asset, df in data.items():
                train_idx_intersect = df.index.intersection(train_idx)
                test_idx_intersect = df.index.intersection(test_idx)

                n_train = len(train_idx_intersect)
                n_test = len(test_idx_intersect)

                if n_train >= n_test:
                    if n_train > 0 and n_test > 0:
                        train[asset] = df.loc[train_idx_intersect]
                        test[asset] = df.loc[test_idx_intersect]

            _, _, assets_trades, _, opt = self.bt_strategy_optimize(data=train, objective=objective, **opt_st_kwargs)
            opt_kwargs = dict(zip(list(self.kwargs.keys()), list(opt.best_solution()[0])))

            signal = pd.DataFrame({asset: self.st(data=df, **opt_kwargs).run()[1] for asset, df in test.items()}).fillna(0)

            if portfolio:
                _, _, weight, _ = self.bt_portfolio_optimize(data=train, assets_trades=assets_trades, objective=objective, **opt_pf_kwargs)

            return signal, weight

    def ft_optimizer(
            self,
            data: Union[pd.DataFrame, dict],
            objective: str = 'Returns_MaxDrawdown_Ratio',
            portfolio: bool = False,
            **kwargs
        ) -> tuple:
        """Run the walk-forward optimization on the provided data"""

        opt_ts_kwargs = kwargs.get('opt_ts_kwargs', {})

        if isinstance(data, pd.DataFrame):
            signals = []
            ts_split = WalkForwardSplit(df=data, **opt_ts_kwargs)
        elif isinstance(data, dict):
            signals, weights = [], []
            ts_split = WalkForwardSplit(df=max(data.values(), key=len), **opt_ts_kwargs)

        for train_idx, test_idx in ts_split:

            if isinstance(data, pd.DataFrame):

                signal = self.ft_runner(
                    data=data,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    objective=objective,
                    portfolio=portfolio,
                    **kwargs
                )

                signals.append(signal)

            elif isinstance(data, dict):

                signal, weight = self.ft_runner(
                    data=data,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    objective=objective,
                    portfolio=portfolio,
                    **kwargs
                )

                signals.append(signal)
                weights.append([weight, test_idx[0], test_idx[-1]])

        signals = pd.concat(signals, axis=0).fillna(0).sort_index()

        if isinstance(data, pd.DataFrame):
            st = self.st(data=data)
            signals = signals.rename(st.market_side)
            trades = st._get_trades(signals=signals)
            stats = self.bt_stats(trades=trades, df=data)

            return trades, stats

        elif isinstance(data, dict):
            assets_trades = []
            assets_stats = {}

            for asset, df in data.items():
                st = self.st(data=df)
                signal = signals[asset].rename(st.market_side)
                trades = st._get_trades(signals=signal)
                if not trades.empty:
                    trades['Asset'] = asset
                    assets_trades.append(trades)
                    assets_stats[asset] = self.bt_stats(trades=trades, df=df)

            assets_trades = pd.concat(assets_trades, axis=0, ignore_index=True) if assets_trades else pd.DataFrame()
            assets_stats = pd.DataFrame(assets_stats).T.reset_index().rename(columns={'index': 'Asset'}) if assets_stats else pd.DataFrame()

            if portfolio:
                trades = []

                for weight, start, end in weights:
                    assets = weight.index.to_list()
                    df = {asset: data[asset].loc[start:end] for asset in assets}
                    assets_trade = assets_trades.loc[
                        (assets_trades['EntryTime'] >= start) &
                        (assets_trades['EntryTime'] < end) &
                        (assets_trades['Asset'].isin(assets))
                    ]

                    trade, _, _ = self.bt_portfolio_run(data=df, assets_trades=assets_trade, weights=weight)
                    trades.append(trade)

                trades = pd.concat(trades, axis=0, ignore_index=True) if trades else pd.DataFrame()

            else:
                trades = assets_trades.copy()
                trades['ReturnPct'] = trades['ReturnPct'] * (1 / len(data))
                trades = trades.groupby('ExitTime', as_index=False).agg({'EntryTime': 'first', 'ReturnPct': 'sum'})
                trades['EquityCurve'] = (trades['ReturnPct'] + 1).cumprod() - 1

            stats = self.bt_stats(trades=trades, df=data)
            return trades, stats, assets_trades, assets_stats

    def bt_stats(self, trades: pd.DataFrame, df: Union[pd.DataFrame, dict, None] = None) -> pd.Series:
        """Calculate the strategy statistics."""

        if len(trades) == 0:
            return pd.Series()

        start, end = trades['EntryTime'].min(), trades['ExitTime'].max()
        if start == end:
            start, end = df.index.min(), df.index.max()

        if isinstance(df, dict):
            returns_pct_buy_hold = pd.DataFrame({
                asset: df[asset].loc[df[asset].index >= start, 'Close'].pct_change().dropna()
                for asset in df.keys()
            }).fillna(0).mean(axis=1)
        elif isinstance(df, pd.DataFrame):
            returns_pct_buy_hold = df.loc[df.index >= start, 'Close'].pct_change().dropna()
        else:
            returns_pct_buy_hold = pd.Series(0, index=pd.date_range(start, end))

        return_cumulate = trades['EquityCurve'].iloc[-1]
        buy_hold_curve = (returns_pct_buy_hold + 1).cumprod() - 1
        buy_hold_returns = buy_hold_curve.iloc[-1]

        n_trades = trades['ReturnPct'].count()
        win_rate = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].count() / n_trades
        min_return = trades['ReturnPct'].min()
        max_return = trades['ReturnPct'].max()

        equity = trades['EquityCurve'] + 1
        drawdown = (equity - equity.cummax()) / equity.cummax()
        max_drawdown = drawdown.min()
        avg_drawdown = drawdown.mean()

        buy_hold_equity= buy_hold_curve + 1
        buy_hold_drawdown = (buy_hold_equity - buy_hold_equity.cummax()) / buy_hold_equity.cummax()
        max_drawdown_buy_hold = buy_hold_drawdown.min()
        avg_drawdown_buy_hold = buy_hold_drawdown.mean()

        if trades.loc[trades['ReturnPct'] < 0, 'ReturnPct'].count() > 0:
            avg_positive_return = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].mean()
            avg_negative_return = trades.loc[trades['ReturnPct'] < 0, 'ReturnPct'].mean()
            avg_profit_factor = avg_positive_return / abs(avg_negative_return)
            profit_factor = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].sum() / trades.loc[trades['ReturnPct'] < 0, 'ReturnPct'].abs().sum()
            win_loss_ratio = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].count() / trades.loc[trades['ReturnPct'] < 0, 'ReturnPct'].count()
        else:
            avg_positive_return = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].mean()
            avg_negative_return = 0
            avg_profit_factor = avg_positive_return / 1e-2
            profit_factor = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].sum() / 1e-2
            win_loss_ratio = trades.loc[trades['ReturnPct'] > 0, 'ReturnPct'].count() / 1

        expectancy = (avg_positive_return * win_rate) - (abs(avg_negative_return) * (1 - win_rate))

        stats_names = ['Start', 'End', 'Returns', 'Returns BnH', 'Max Drawdown', 'Max Drawdown BnH', 'Number Of Trades', 'Win Rate',
                       'Profit Factor', 'Win Loss Ratio', 'Max Return', 'Min Return', 'Avg Profit Factor', 'Expectancy',
                       'Avg Positive Return', 'Avg Negative Return', 'Avg Drawdown', 'Avg Drawdown BnH']

        stats = [start, end, return_cumulate, buy_hold_returns, max_drawdown, max_drawdown_buy_hold, n_trades, win_rate,
                 profit_factor, win_loss_ratio, max_return, min_return, avg_profit_factor, expectancy,
                 avg_positive_return, avg_negative_return, avg_drawdown, avg_drawdown_buy_hold]

        return pd.Series({k:v for k,v in zip(stats_names, stats)})

    def fn_objective(self, stats: pd.Series, objective: str = 'Returns_MaxDrawdown_Ratio') -> float:
        """Calculate the objective value based on the provided statistics and objective type"""

        if stats.empty:
            return 0

        if objective in stats.index:
            return stats[objective]

        obj_stats = stats.copy()

        if objective == 'Returns_MaxDrawdown_Ratio':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])
            obj_stats['Max Drawdown BnH'] = np.abs(obj_stats['Max Drawdown BnH'])

            if obj_stats['Returns'] < 0:
                obj_stats['Returns'] = 0

            if obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01
            if obj_stats['Max Drawdown BnH'] < 0.01:
                obj_stats['Max Drawdown BnH'] = 0.01

            ratio_drawdown = obj_stats['Max Drawdown'] / obj_stats['Max Drawdown BnH']
            value = obj_stats['Returns'] / ratio_drawdown

        elif objective == 'Returns_MaxDrawdown':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Returns'] < 0:
                obj_stats['Returns'] = 0
            elif obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01

            value = obj_stats['Returns'] / obj_stats['Max Drawdown']

        elif objective == 'ProfitFactor_MaxDrawdown':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Avg Profit Factor'] < 1:
                obj_stats['Avg Profit Factor'] = 0
            elif obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01

            value = obj_stats['Avg Profit Factor'] * obj_stats['Number Of Trades'] / obj_stats['Max Drawdown']

        return value if isinstance(value, (int, float)) else 0

    def st_fitness_func(self, ga_instance, solution, solution_idx):
        solution_kwargs = dict(zip(list(self.kwargs.keys()), list(solution)))
        if isinstance(self._opt_data, pd.DataFrame):
            _, stats = self.bt_strategy_run(self._opt_data, **solution_kwargs)
        elif isinstance(self._opt_data, dict):
            _, stats, _, _ = self.bt_strategy_run(self._opt_data, **solution_kwargs)
        return self.fn_objective(stats, self._opt_objective)

    def pf_fitness_func(self, ga_instance, solution, solution_idx):
        solution = list(solution)
        if sum(solution) > 1\
        or sum(solution) < 0.95:
            return 0
        _, stats, _ = self.bt_portfolio_run(data=self._opt_data, assets_trades=self._opt_assets_trades, weights=solution)
        return self.fn_objective(stats, self._opt_objective)
