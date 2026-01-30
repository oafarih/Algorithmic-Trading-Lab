import os
import warnings
from typing import Union, Any

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from backtester.data.loader import AssetsLoader
from backtester.backtest.backtesting import Backtest
from backtester.strategy.strategies import MomentumPctAtr, MomentumPctAdx, DynamicDCA, TurtleTrader, MomentumPctAtrDC, SwingStrategyVect, SwingStrategy

warnings.filterwarnings("ignore")

class Run:
    """Class to run the back-testing, forward-testing and optimizations for a strategy"""

    def __init__(
            self,
            market: str = 'crypto',
            assets: Union[list[str], str, int] = 'BTC',
            timeframe: str = 'hour',
            freq: int = 1
        ) -> None:
        """Initialize the backtest strategy with market, mode, and parameters"""

        self.market = market
        self.assets = assets
        self.timeframe = timeframe
        self.freq = freq

        self.setup()

    def setup(self):
        """Setup function to initialize parameters"""

        plt.style.use('classic')

        load_dotenv()

        self.setup_data()
        self.setup_strategy()
        self.setup_portfolio()
        self.setup_walk_forward()

        self.bt = Backtest(strategy=self.st, **self.st_kwarg)

    def setup_data(self):
        """Setup function to load the data"""

        if isinstance(self.assets, int):
            self.mode = 'solo' if self.assets == 1 else 'multi'
            self.assets, preloaded_data = self.get_assets_and_data(self.assets, self.market)

            if self.mode == 'solo':
                asset = self.assets[0]
                df = preloaded_data[asset]
                self.data = AssetsLoader(asset, self.market, df=df, fill_bars=True).time_bars(timeframe=self.timeframe, freq=self.freq)
                self.n_assets = 1
            else:
                self.data = {
                    asset: AssetsLoader(asset, self.market, df=preloaded_data[asset], fill_bars=True).time_bars(timeframe=self.timeframe, freq=self.freq)
                    for asset in self.assets
                }
                self.n_assets = len(self.data)

        elif isinstance(self.assets, str):
            self.mode = 'solo'
            self.data = AssetsLoader(self.assets, self.market, fill_bars=True).time_bars(timeframe=self.timeframe, freq=self.freq)
            self.n_assets = 1

        elif isinstance(self.assets, list):
            self.mode = 'multi'
            self.data = {
                a: AssetsLoader(a, self.market, fill_bars=True).time_bars(timeframe=self.timeframe, freq=self.freq)
                for a in self.assets
            }
            self.n_assets = len(self.data)

    def setup_strategy(self):
        """Setup function to initialize the strategy parameters"""

        self.strategy = 'swing_strategy_vect'
        self.objective = 'Returns_MaxDrawdown_Ratio' # 'Returns_MaxDrawdown_Ratio' | 'Expectancy'

        if self.strategy == 'pct_atr':

            self.st = MomentumPctAtr
            if self.timeframe == 'hour':
                self.st_kwarg = {'period_fast': 48, 'period_slow': 240, 'threshold_fast': 0.02, 'threshold_slow': 0.04, 'threshold_atr': 1.02}
                self.bt_space = [{'low': 24, 'high': 36, "step": 2},
                                {'low': 300, 'high': 360, "step": 6},
                                {'low': 0.000, 'high': 0.004, "step": 0.001},
                                {'low': 0.002, 'high': 0.006, "step": 0.001},
                                {'low': 1.000, 'high': 1.050, "step": 0.005}]

        if self.strategy == 'pct_atr_dc':

            self.st = MomentumPctAtrDC
            if self.timeframe == 'day':
                self.st_kwarg = {'period_fast': 2, 'period_slow': 10, 'threshold_fast': 0.02, 'threshold_slow': 0.04, 'threshold_atr': 1.05, 'buffer_size': 0, 'position_size': 0.1}
                self.bt_space = [{'low': 2, 'high': 5, "step": 1},
                                {'low': 10, 'high': 30, "step": 1},
                                {'low': 0.000, 'high': 0.03, "step": 0.005},
                                {'low': 0.02, 'high': 0.05, "step": 0.005},
                                {'low': 1.00, 'high': 1.20, "step": 0.01},
                                {'low': 0, 'high': 2, "step": 1},
                                {'low': 0.01, 'high': 0.20, "step": 0.01}]
            elif self.timeframe == 'hour':
                self.st_kwarg = {'period_fast': 48, 'period_slow': 240, 'threshold_fast': 0.02, 'threshold_slow': 0.04, 'threshold_atr': 1.02, 'buffer_size': 24, 'position_size': 0.01}
                self.bt_space = [{'low': 24, 'high': 36, "step": 2},
                                {'low': 300, 'high': 360, "step": 6},
                                {'low': 0.000, 'high': 0.004, "step": 0.001},
                                {'low': 0.002, 'high': 0.006, "step": 0.001},
                                {'low': 1.000, 'high': 1.050, "step": 0.005},
                                {'low': 12, 'high': 72, "step": 12},
                                {'low': 0.01, 'high': 0.10, "step": 0.01}]

        if self.strategy == 'swing_strategy_vect':

            self.st = SwingStrategyVect
            if self.timeframe == 'week':
                self.st_kwarg = {'period': 12, 'period_stop': 4, 'pct_entry': 0.1}
                self.bt_space = [{'low': 4, 'high': 52, "step": 2},
                                 {'low': 4, 'high': 26, "step": 2},
                                 {'low': 0.01, 'high': 0.30, "step": 0.01}]
            if self.timeframe == 'day':
                self.st_kwarg = {'period': 45, 'period_stop': 30, 'pct_entry': 0.1}
                self.bt_space = [{'low': 30, 'high': 90, "step": 2},
                                 {'low': 15, 'high': 90, "step": 2},
                                 {'low': 0.05, 'high': 0.25, "step": 0.01}]
            elif self.timeframe == 'hour':
                self.st_kwarg = {'period': 24*14, 'period_stop': 24*7, 'pct_entry': 0.14}
                self.bt_space = [{'low': 24*5, 'high': 24*30, "step": 12},
                                 {'low': 24*5, 'high': 24*30, "step": 12},
                                 {'low': 0.10, 'high': 0.15, "step": 0.01}]

        if self.strategy == 'pct_adx':

            self.st = MomentumPctAdx
            if self.timeframe == 'hour':
                self.st_kwarg = {'period_fast': 24, 'period_slow': 300, 'threshold_fast': 0.02, 'threshold_slow': 0.04, 'threshold_adx': 10.0}
                self.bt_space = [{'low': 24, 'high': 48, "step": 2},
                                {'low': 300, 'high': 360, "step": 6},
                                {'low': 0.000, 'high': 0.004, "step": 0.001},
                                {'low': 0.002, 'high': 0.006, "step": 0.001},
                                {'low': 10.0, 'high': 20.0, "step": 1.0}]

        if self.strategy == 'dynamic_dca':

            self.st = DynamicDCA
            if self.timeframe == 'day':
                self.st_kwarg = {'period': 7, 'pct': 0.10, 'buffer_size': 7, 'position_size': 0.01}
                self.bt_space = [{'low': 5, 'high': 15, "step": 1},
                                {'low': 0.10, 'high': 0.15, "step": 0.01},
                                {'low': 5, 'high': 15, "step": 1},
                                {'low': 0.010, 'high': 0.02, "step": 0.005}]
            elif self.timeframe == 'hour':
                self.st_kwarg = {'period': 24*5, 'pct': 0.10, 'buffer_size': 12, 'position_size': 0.01}
                self.bt_space = [{'low': 24, 'high': 24*7, "step": 12},
                                {'low': 0.05, 'high': 0.15, "step": 0.01},
                                {'low': 6, 'high': 48, "step": 6},
                                {'low': 0.010, 'high': 0.02, "step": 0.005}]

        if self.strategy == 'turtle_trading':

            self.st = TurtleTrader
            if self.timeframe == 'day':
                self.st_kwarg = {'period_entry': 55, 'period_exit': 10, 'pct_pyramid': 0.01, 'position_size': 0.02, 'max_positions': 10, 'sl_multiplier': 2.0}
                self.bt_space = [{'low': 20, 'high': 60, "step": 5},
                                {'low': 10, 'high': 20, "step": 2},
                                {'low': 0.005, 'high': 0.015, "step": 0.001},
                                {'low': 0.02, 'high': 0.05, "step": 0.01},
                                {'low': 10, 'high': 50, "step": 5},
                                {'low': 2.0, 'high': 3.0, "step": 0.5}]
            elif self.timeframe == 'hour':
                self.st_kwarg = {'period_entry': 24*15, 'period_exit': 24*5, 'pct_pyramid': 0.005, 'position_size': 0.02, 'max_positions': 10, 'sl_multiplier': 2.0}
                self.bt_space = [{'low': 24*7, 'high': 24*30, "step": 24},
                                {'low': 24, 'high': 24*10, "step": 24},
                                {'low': 0.005, 'high': 0.010, "step": 0.001},
                                {'low': 0.02, 'high': 0.05, "step": 0.01},
                                {'low': 10, 'high': 50, "step": 5},
                                {'low': 2.0, 'high': 3.0, "step": 0.5}]

        if self.strategy == 'swing_strategy':

            self.st = SwingStrategy
            if self.timeframe == 'week':
                self.st_kwarg = {'period': 12, 'pct': 0.05, 'sl_multiplier': 1.0, 'tp_multiplier': 4.0}
                self.bt_space = [{'low': 14, 'high': 90, "step": 1},
                                 {'low': 0.05, 'high': 0.25, "step": 0.025},
                                 {'low': 1.0, 'high': 2.0, "step": 0.1},
                                 {'low': 2.0, 'high': 10.0, "step": 0.1}]
            elif self.timeframe == 'day':
                self.st_kwarg = {'period': 30, 'pct': 0.05, 'sl_multiplier': 1.0, 'tp_multiplier': 2.0}
                self.bt_space = [{'low': 14, 'high': 90, "step": 1},
                                 {'low': 0.03, 'high': 0.15, "step": 0.01},
                                 {'low': 1.0, 'high': 2.0, "step": 0.5},
                                 {'low': 2.0, 'high': 4.0, "step": 0.5}]
            elif self.timeframe == 'hour':
                self.st_kwarg = {'period': 24*14, 'pct': 0.05, 'sl_multiplier': 1.0, 'tp_multiplier': 2.0}
                self.bt_space = [{'low': 24*7, 'high': 24*30, "step": 12},
                                 {'low': 0.03, 'high': 0.15, "step": 0.01},
                                 {'low': 1.0, 'high': 2.0, "step": 0.5},
                                 {'low': 2.0, 'high': 4.0, "step": 0.5}]

        self.opt_st_kwargs = {
            'num_generations': 500,
            'num_parents_mating': 2,
            'sol_per_pop': 10,
            'num_genes': len(self.bt_space),
            'keep_elitism': 3,
            'mutation_type': 'random',
            'mutation_probability': 0.5,
            'crossover_type': 'single_point',
            'crossover_probability': 0.5,
            'gene_space': self.bt_space,
            'gene_type': [self.get_type(v['step']) for v in self.bt_space],
            'stop_criteria': 'saturate_30',
            'parallel_processing': ["process", 32],
            'save_solutions': True,
            'suppress_warnings': True
        }

    def setup_portfolio(self):
        """Setup function to initialize the portfolio optimization parameters"""

        self.pf_low, self.pf_high, self.pf_step = 0.00, 0.20, 0.01
        self.pf_space_type = [(float, 2)] * self.n_assets
        self.pf_space = [{'low': self.pf_low, 'high': self.pf_high, 'step': self.pf_step}] * self.n_assets

        self.opt_pf_kwargs = {
            'num_generations': 500,
            'num_parents_mating': 25,
            'sol_per_pop': 50,
            'num_genes': len(self.pf_space),
            'keep_elitism': 10,
            'mutation_type': 'random',
            'mutation_probability': 0.5,
            'crossover_type': 'single_point',
            'crossover_probability': 0.5,
            'gene_space': self.pf_space,
            'gene_type': self.pf_space_type,
            'stop_criteria': 'saturate_50',
            'parallel_processing': ["process", 16],
            'save_solutions': True,
            'suppress_warnings': True
        }

    def setup_walk_forward(self):
        """Setup function to initialize the walk-forward testing parameters"""

        self.opt_ts_kwargs = {
            'tf': 'year',
            'n_train': 3,
            'n_test': 1,
            'anchored': True
        }

        self.ft_kwargs = {'opt_st_kwargs': self.opt_st_kwargs, 'opt_ts_kwargs': self.opt_ts_kwargs, 'opt_pf_kwargs': self.opt_pf_kwargs}

    def run_strategy(self):
        """Run the backtest strategy"""

        results = self.bt.bt_strategy_run(self.data, **self.st_kwarg)
        return results

    def run_strategy_optimization(self):
        """Run the strategy optimization"""

        results = self.bt.bt_strategy_optimize(
            data=self.data,
            objective=self.objective,
            **self.opt_st_kwargs
        )
        return results

    def run_portfolio_optimization(self, assets_trades: pd.DataFrame):
        """Run the portfolio optimization"""

        results = self.bt.bt_portfolio_optimize(
            data=self.data,
            assets_trades=assets_trades,
            objective=self.objective,
            **self.opt_pf_kwargs
        )
        return results

    def run_walk_forward(self, date: str, portfolio: bool = False):
        """Run the walk-forward test"""

        if self.mode == 'solo':

            train_idx = self.data.index[self.data.index < date]
            test_idx = self.data.index[self.data.index >= date]

            results = self.bt.ft_run(
                data=self.data,
                train_idx=train_idx,
                test_idx=test_idx,
                objective=self.objective,
                portfolio=portfolio,
                **self.ft_kwargs
            )

        elif self.mode == 'multi':

            df_max = max(self.data.values(), key=len)
            train_idx = df_max.index[df_max.index < date]
            test_idx = df_max.index[df_max.index >= date]

            data = {asset: df for asset, df in self.data.items() if len(df) >= 2*len(test_idx)}

            results = self.bt.ft_run(
                data=data,
                train_idx=train_idx,
                test_idx=test_idx,
                objective=self.objective,
                portfolio=portfolio,
                **self.ft_kwargs
            )

        return results

    def run_walk_forward_optimization(self, portfolio: bool = False):
        """Run the walk-forward optimization"""

        results = self.bt.ft_optimize(
            data=self.data,
            objective=self.objective,
            portfolio=portfolio,
            **self.ft_kwargs
        )
        return results

    def run_walk_forward_optimizer(self, portfolio: bool = False):
        """Run the walk-forward optimization"""

        results = self.bt.ft_optimizer(
            data=self.data,
            objective=self.objective,
            portfolio=portfolio,
            **self.ft_kwargs
        )
        return results

    def get_opt_kwargs(self, opt: Any) -> dict:
        """Get the best optimization parameters"""
        arg_name = list(self.st_kwarg.keys())
        arg_value = list(opt.best_solution()[0])
        return {k: v for k, v in zip(arg_name, arg_value)}

    def get_opt_solutions(self, opt: Any) -> pd.DataFrame:
        """Get the optimization solutions as a DataFrame"""
        arg_name = list(self.st_kwarg.keys())
        solutions = pd.DataFrame(opt.solutions, columns=arg_name)
        fitness = pd.Series(opt.solutions_fitness, name='Fitness')
        return pd.concat([solutions, fitness], axis=1)

    def get_assets_and_data(self, n_assets: int, market: str, method: str = 'date') -> tuple[list[str], dict[str, pd.DataFrame]]:
        """Get the n largest assets and their DataFrames based on date or size in the data directory."""

        if n_assets < 1:
            raise ValueError("n_assets must be at least 1.")

        data_dir = os.path.join(os.getenv('root_path'), os.getenv(f'path_{market}'))
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory {data_dir} does not exist.")

        file_extension = os.getenv('file_extension', '.parquet')
        files = [f for f in os.listdir(data_dir) if f.endswith(file_extension)]
        if len(files) == 0:
            raise FileNotFoundError(f"No files found in {data_dir} with extension {file_extension}.")

        data_map = {}
        metrics = {}

        for f in files:
            full_path = os.path.join(data_dir, f)
            if not os.path.isfile(full_path):
                continue
            df = pd.read_parquet(full_path)
            data_map[f] = df
            if method == 'date':
                metrics[f] = df.index.min()
            elif method == 'size':
                metrics[f] = os.path.getsize(full_path)

        selected_files = pd.Series(metrics).dropna()
        selected_files = (
            selected_files.nsmallest(n_assets) if method == 'date'
            else selected_files.nlargest(n_assets)
        ).index.tolist()

        clean_name = lambda f: f.replace(file_extension, '')
        asset_names = [clean_name(f) for f in selected_files]
        asset_data = {clean_name(f): data_map[f] for f in selected_files}

        return asset_names, asset_data

    def get_type(self, value):

        if isinstance(value, int):
            return int

        elif isinstance(value, float):
            decimal_str = str(value).split(".")[-1]
            precision = len(decimal_str.rstrip('0'))
            return (float, precision)

        else:
            return type(value)

    def plot_curve(self, trades: pd.DataFrame) -> None:
        """Plot the equity curve of the strategy"""

        if trades.empty:
            print("No trades to plot.")
            return

        trade_start, trade_end = trades['EntryTime'].min(), trades['ExitTime'].max()

        eq = (trades['ReturnPct'] + 1).cumprod()
        eq.index = trades['ExitTime']
        eq_final = eq.iloc[-1] - 1
        eq_cummax = eq.cummax()
        drawdown = (eq - eq_cummax) / eq_cummax
        max_drawdown = drawdown.min()
        idx_max_drawdown = drawdown.idxmin()

        plt.figure(figsize=(15, 8))
        plt.plot(
            eq_cummax.index, eq_cummax.apply(np.log),
            label=f'Strategy Curve Tops', color='red', alpha=.5
        )
        plt.plot(
            eq.index, eq.apply(np.log),
            label=f'Strategy Curve {eq_final*100:.1f} %', color='green'
        )
        plt.scatter(
            idx_max_drawdown, np.log(eq.loc[idx_max_drawdown]).min(),
            label=f'Max Drawdown {max_drawdown*100:.1f} %', color='black', s=50, marker='o'
        )

        if isinstance(self.data, pd.DataFrame):
            df = self.data.loc[trade_start:trade_end]
            eq_bnh = (df['Close'].pct_change().fillna(0) + 1).cumprod()

        elif isinstance(self.data, dict):
            idx_max = max(self.data.values(), key=lambda x: len(x)).index
            bnh_returns = []

            for df in self.data.values():
                asset_ret = df['Close'].pct_change().fillna(0)
                if df.index.min() > trade_start or df.index.max() < trade_end:
                    asset_ret = asset_ret.reindex(idx_max).fillna(0)
                asset_ret = asset_ret.loc[trade_start:trade_end]
                bnh_returns.append(asset_ret)

            bnh_returns = pd.concat(bnh_returns, axis=1).fillna(0).mean(axis=1)
            eq_bnh = (bnh_returns + 1).cumprod()

        eq_bnh_final = eq_bnh.iloc[-1] - 1
        eq_cummax_bnh = eq_bnh.cummax()
        drawdown_bnh = (eq_bnh - eq_cummax_bnh) / eq_cummax_bnh
        max_drawdown_bnh = drawdown_bnh.min()
        idx_max_drawdown_bnh = drawdown_bnh.idxmin()

        plt.plot(
            eq_bnh.index, np.log(eq_bnh),
            label=f'BnH Strategy Curve {eq_bnh_final*100:.1f} %', alpha=.5, color='blue'
        )
        plt.scatter(
            idx_max_drawdown_bnh, np.log(eq_bnh.loc[idx_max_drawdown_bnh]),
            label=f'BnH Max Drawdown {max_drawdown_bnh*100:.1f} %', color='black', s=50, marker='o'
        )

        plt.title('Equity Curve', fontsize=16)
        plt.xlabel('Time', fontsize=14)
        plt.ylabel('Log Returns', fontsize=14)
        plt.xlim(trade_start, trade_end)
        plt.legend(loc='upper left', fontsize=12)
        plt.grid()
        plt.show()

    def plot_hist(self, trades: pd.DataFrame, q: float = 0.95) -> None:
        """Plot the histogram of trades returns distribution"""
        if trades.empty:
            print("No trades to plot.")
            return

        q1 = trades['ReturnPct'].quantile(1 - q)
        q3 = trades['ReturnPct'].quantile(q)
        _trades = trades[(trades['ReturnPct'] >= q1) & (trades['ReturnPct'] <= q3)]
        bins = len(_trades) // 5 if len(_trades) > 5 else 1

        ax = _trades.plot(x='ExitTime', y='ReturnPct', kind='hist', color='blue', edgecolor='blue',
                          layout=(1, 1), figsize=(12, 8), bins=bins, density=True, alpha=0.75)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=1)

        est_returns, est_density, _, _ = self.fit_distribution(_trades)
        plt.plot(est_returns, est_density, label='Fitted Distribution', color='green', linewidth=5)

        plt.title('Trades Returns Distribution', fontsize=16)
        plt.xlabel('Returns', fontsize=14)
        plt.tight_layout()
        plt.show()

    def plot_trades(self, start: str, end: str, trades: pd.DataFrame) -> None:
        """Plot the trades on the price chart"""

        if trades.empty:
            print("No trades to plot")
            return

        start = pd.to_datetime(start)
        end = pd.to_datetime(end)

        if isinstance(self.data, pd.DataFrame):
            eq = (self.data.loc[start:end, 'Close'].pct_change().fillna(0) + 1).cumprod() - 1
        elif isinstance(self.data, dict):
            eq = [df.loc[start:end, 'Close'].pct_change().fillna(0) for df in self.data.values() if not df.empty]
            eq = (pd.concat(eq, axis=1).mean(axis=1) + 1).cumprod() - 1

        plt.figure(figsize=(15, 8))
        plt.plot(eq, label='Equity Curve', alpha=0.5)

        trades = trades[(trades['EntryTime'] >= start) & (trades['ExitTime'] <= end)]
        t_entry = trades['EntryTime'].values
        t_exit = trades['ExitTime'].values

        plt.scatter(t_entry, eq.loc[t_entry], color='green', marker='^', s=50)
        plt.scatter(t_exit, eq.loc[t_exit], color='red', marker='v', s=50)

        plt.xlim(start, end)
        plt.title('Trades')
        plt.xlabel('Time')
        plt.ylabel('Equity')
        plt.legend(loc='upper left', fontsize=12)
        plt.grid()
        plt.show()

    def fit_distribution(self, trades: pd.DataFrame) -> tuple:
        """ Fit various distributions to the returns of trades and return the best fit. """

        returns = trades['ReturnPct'].dropna().to_numpy()
        fit_results = {}
        distributions = ['pearson3', 'skewnorm', 't', 'norm', 'expon', 'lognorm']

        for dist_name in distributions:
            dist = getattr(stats, dist_name)
            params = dist.fit(returns)

            test_statistic, _ = stats.kstest(returns, dist_name, args=params)
            fit_results[dist_name] = {'ks_stat': test_statistic, 'params': params}

        fit_results = pd.DataFrame(fit_results).T.sort_values(by='ks_stat', ascending=True)

        best_estimator = getattr(stats, fit_results.index[0])
        best_params = fit_results['params'].iloc[0]
        est_returns = np.linspace(returns.min(), returns.max(), len(returns) * 100)
        est_density = best_estimator.pdf(est_returns, *params)

        return est_returns, est_density, best_estimator, best_params

    def monte_carlo_simulation(self, trades: pd.DataFrame, n_simulations: int = 1000, n_trials: int = 10000, confidence_lvl: float = 0.95) -> pd.DataFrame:
        """Run a Monte Carlo simulation on the trades returns to estimate risk and performance metrics."""

        _, _, best_estimator, best_params = self.fit_distribution(trades)

        simulated_returns = best_estimator.rvs(*best_params, size=(n_trials, n_simulations))

        mcs_returns = pd.DataFrame(simulated_returns).T
        mcs_eqs = (mcs_returns + 1).cumprod() - 1
        mcs_returns = mcs_eqs.iloc[-1]
        mcs_conf_interval = mcs_returns.quantile([1 - confidence_lvl, confidence_lvl])
        mcs_conf_mask = (mcs_returns >= mcs_conf_interval.iloc[0]) & (mcs_returns <= mcs_conf_interval.iloc[1])

        mcs_returns = mcs_returns[mcs_conf_mask]
        mcs_eqs_max_dd = (mcs_eqs + 1).loc[:, mcs_conf_mask]
        mcs_max_dds = ((mcs_eqs_max_dd - mcs_eqs_max_dd.cummax()) / mcs_eqs_max_dd.cummax()).min()

        mcs_return = mcs_returns.mean().item()
        mcs_max_drawdown = mcs_max_dds.mean().item()
        mcs_win_probability = (mcs_returns > 0).mean().item()

        return mcs_return, mcs_max_drawdown, mcs_win_probability
