from typing import Optional

import pandas as pd
import numpy as np
from scipy.stats import t as t_dist


class TradeSimulations:
    """Resampling and simulation methods for trade return analysis."""

    def __init__(self, trades: pd.DataFrame) -> None:
        """
        Initialize with a trades DataFrame.

        Parameters
        ----------
        trades : pd.DataFrame
            Trades DataFrame containing at least a 'ReturnPct' column.
        """
        self.trades = trades

    def permutation_returns(self, n: int) -> pd.DataFrame:
        """
        Permutation resampling of trade returns (shuffle without replacement).

        Generates n random permutations of the observed ReturnPct values,
        preserving the exact set of returns while breaking temporal ordering.
        Useful for testing whether path-dependent statistics (e.g. drawdown,
        streaks) are driven by trade sequencing.

        Parameters
        ----------
        n : int
            Number of permutations to produce.

        Returns
        -------
        pd.DataFrame
            DataFrame where each column is a permuted 'ReturnPct' series.
            Columns are named 'perm_0', 'perm_1', etc.
        """
        returns = self.trades['ReturnPct'].to_numpy(copy=True)
        shuffles = []
        for _ in range(n):
            shuffled = np.copy(returns)
            np.random.shuffle(shuffled)
            shuffles.append(pd.Series(shuffled, index=self.trades.index))
        df_shuffles = pd.concat(shuffles, axis=1)
        df_shuffles.columns = [f'perm_{i}' for i in range(n)]
        return df_shuffles

    def bootstrap_returns(self, n_simulations: int, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Bootstrap resampling of trade returns (sampling with replacement).

        Draws trade returns from the observed ReturnPct with replacement,
        allowing some values to appear multiple times and others to be omitted.
        Useful for estimating confidence intervals around strategy statistics
        (e.g. mean return, Sharpe ratio).

        Parameters
        ----------
        n_simulations : int
            Number of bootstrap samples to generate.
        sample_size : int, optional
            Number of trades per bootstrap sample (defaults to the original
            number of trades).

        Returns
        -------
        pd.DataFrame
            DataFrame where each column is a bootstrap-resampled return series.
            Columns are named 'boot_0', 'boot_1', etc.
        """
        returns = self.trades['ReturnPct'].to_numpy(copy=True)
        n_trades = len(returns) if sample_size is None else sample_size

        sims = []
        for i in range(n_simulations):
            sim_returns = np.random.choice(returns, size=n_trades, replace=True)
            sims.append(pd.Series(sim_returns, name=f'boot_{i}'))
        df_boot = pd.concat(sims, axis=1)
        df_boot.columns = [f'boot_{i}' for i in range(n_simulations)]
        return df_boot

    def monte_carlo_returns(self, n_simulations: int, sample_size: Optional[int] = None, dist: str = 'normal') -> pd.DataFrame:
        """
        Monte Carlo simulation of trade returns from a fitted parametric distribution.

        Estimates distribution parameters (mean, std) from the observed ReturnPct
        and generates synthetic return paths. Unlike permutation or bootstrap
        methods, the simulated values are not constrained to observed data.

        Parameters
        ----------
        n_simulations : int
            Number of Monte Carlo paths to generate.
        sample_size : int, optional
            Number of trades per simulated path (defaults to the original
            number of trades).
        dist : str, optional
            Distribution to sample from. Supported: 'normal', 'laplace',
            'student_t'. Default is 'normal'.

        Returns
        -------
        pd.DataFrame
            DataFrame where each column is a simulated return path.
            Columns are named 'mc_0', 'mc_1', etc.

        Raises
        ------
        ValueError
            If `dist` is not one of the supported distributions.
        """
        supported = ('normal', 'laplace', 'student_t')
        if dist not in supported:
            raise ValueError(f"dist must be one of {supported}, got '{dist}'")

        returns = self.trades['ReturnPct']
        mu, sigma = returns.mean(), returns.std()
        n_trades = len(returns) if sample_size is None else sample_size

        if dist == 'normal':
            sims = np.random.normal(loc=mu, scale=sigma, size=(n_trades, n_simulations))
        elif dist == 'laplace':
            scale = sigma / np.sqrt(2)
            sims = np.random.laplace(loc=mu, scale=scale, size=(n_trades, n_simulations))
        elif dist == 'student_t':
            params = t_dist.fit(returns)
            sims = t_dist.rvs(*params, size=(n_trades, n_simulations))

        return pd.DataFrame(sims, columns=[f'mc_{i}' for i in range(n_simulations)])

    def simulation_stats(self, df_returns: pd.DataFrame) -> pd.DataFrame:
        """
        Compute per-simulation KPIs from a DataFrame of simulated trade returns.

        Calculates the same trade-level and equity-level statistics produced by
        TradeStatistics, applied independently to each simulation column.

        Parameters
        ----------
        df_returns : pd.DataFrame
            DataFrame where each column is a simulated return series, as
            returned by permutation_returns, bootstrap_returns, or
            monte_carlo_returns.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per simulation and columns for each KPI:
            Returns, Max Drawdown, Avg Drawdown, Number Of Trades, Win Rate,
            Win Loss Ratio, Profit Factor, Avg Profit Factor,
            Avg Positive Return, Avg Negative Return, Expectancy,
            Max Return, Min Return, Std Returns.
        """
        if df_returns.empty:
            return pd.DataFrame()

        positive_mask = df_returns > 0
        negative_mask = df_returns < 0

        # --- Equity stats ---
        cumulative = (df_returns + 1).cumprod() - 1
        wealth = cumulative + 1
        running_max = wealth.cummax()
        drawdown = (wealth - running_max) / running_max.replace(0, 1)

        total_returns = cumulative.iloc[-1].round(4)
        max_drawdown = drawdown.min().round(4)
        avg_drawdown = drawdown.mean().round(4)

        # --- Trade-level stats ---
        n_trades = df_returns.count()

        n_positive = positive_mask.sum()
        n_negative = negative_mask.sum()

        positive_sum = df_returns.where(positive_mask, 0.0).sum()
        negative_sum = df_returns.where(negative_mask, 0.0).sum().abs()
        positive_mean = df_returns.where(positive_mask).mean()
        negative_mean = df_returns.where(negative_mask).mean()

        win_rate = (n_positive / n_trades.replace(0, 1)).round(4)
        win_loss_ratio = (n_positive / n_negative.replace(0, 1)).round(2)
        profit_factor = (positive_sum / negative_sum.replace(0, 1)).round(2)
        avg_profit_factor = (positive_mean / negative_mean.abs().replace(0, 1)).round(2)

        avg_win = positive_mean.fillna(0)
        avg_loss = negative_mean.abs().fillna(0)
        expectancy = (avg_win * win_rate - avg_loss * (1 - win_rate)).round(4)

        stats = pd.DataFrame({
            'Returns': total_returns,
            'Max Drawdown': max_drawdown,
            'Avg Drawdown': avg_drawdown,
            'Number Of Trades': n_trades,
            'Win Rate': win_rate,
            'Win Loss Ratio': win_loss_ratio,
            'Profit Factor': profit_factor,
            'Avg Profit Factor': avg_profit_factor,
            'Avg Positive Return': positive_mean.round(4),
            'Avg Negative Return': negative_mean.round(4),
            'Expectancy': expectancy,
            'Max Return': df_returns.max().round(4),
            'Min Return': df_returns.min().round(4),
            'Std Returns': df_returns.std().round(4)
        })

        return stats
