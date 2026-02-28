from typing import Dict, Tuple, Union

import pandas as pd
import numpy as np

class TradeStatistics:
    """Compute backtest statistics (returns, drawdown, win rate, profit factor, etc.)."""

    def __init__(
            self,
            trades: pd.DataFrame,
            df: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
            market_side: str,
            commission: float = 0.0,
            weights: Union[pd.Series, None] = None
        ) -> None:
        """
        Initialize with trades and price data for strategy and buy-and-hold stats.

        Parameters
        ----------
        trades : pd.DataFrame
            Trades DataFrame with EntryTime, ExitTime, EntryPrice, ExitPrice, ReturnPct.
        df : Union[pd.DataFrame, Dict[str, pd.DataFrame]]
            OHLCV data (single DataFrame or dict of DataFrames for portfolio).
        market_side : str
            'long', 'short', or 'both'.
        commission : float, optional
            Commission per trade (default 0.0).
        weights : Union[pd.Series, None], optional
            Asset weights for portfolio (default None).
        """
        self.trades = trades
        self.df = df
        self.market_side = market_side
        self.commission = commission
        self.weights = self._check_weights(weights)

    def bt_stats(self) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Compute strategy and buy-and-hold statistics and evolution series.

        Returns
        -------
        Tuple[pd.Series, pd.DataFrame]
            stats: Series of metric names to values; evolution: DataFrame with EquityCurve and Drawdown.
        """
        if self.trades.empty:
            return pd.Series(), pd.DataFrame()

        st_stats, st_evolution = self._strategy_performance()
        bnh_stats, bnh_evolution = self._buy_hold_performance()

        stats = self._format_stats(pd.concat([st_stats, bnh_stats], axis=0))
        evolution = pd.concat([st_evolution, bnh_evolution], axis=1).dropna()

        return stats, evolution

    def _strategy_performance(self) -> Tuple[pd.Series, pd.DataFrame]:

        pct_returns = self.trades['ReturnPct']

        if isinstance(self.df, pd.DataFrame):
            pct_returns_equity = self._get_strategy_returns()
        
        elif isinstance(self.df, dict):
            pct_returns_equity = self._get_portfolio_returns()

        cumulative_returns = self._get_cumulative_returns(pct_returns_equity)
        drawdown = self._get_drawdown(cumulative_returns)

        stats = pd.concat([
            self._get_equity_stats(cumulative_returns, drawdown),
            self._get_returns_stats(pct_returns)
        ], axis=0)

        evolution = pd.DataFrame({
            'EquityCurve': cumulative_returns,
            'Drawdown': drawdown
        })

        return stats, evolution
    
    def _buy_hold_performance(self) -> Tuple[pd.Series, pd.DataFrame]:

        if isinstance(self.df, pd.DataFrame):
            pct_returns = self.df.loc[
                (self.df.index >= self.trades['EntryTime'].min()) &
                (self.df.index <= self.trades['ExitTime'].max()), 'Close'
            ].pct_change().dropna()
        
        elif isinstance(self.df, dict):
            dfs = self.df.copy()
            assets_returns = []
            for asset, df in dfs.items():
                trades = self.trades.loc[self.trades['Asset'] == asset]
                asset_returns = df.loc[
                    (df.index >= trades['EntryTime'].min()) &
                    (df.index <= trades['ExitTime'].max()), 'Close'
                ].pct_change().dropna()
                asset_returns.name = asset
                assets_returns.append(asset_returns)

            pct_returns = pd.concat(assets_returns, axis=1).fillna(0).mul(self.weights).sum(axis=1)

        cumulative_returns = self._get_cumulative_returns(pct_returns)
        drawdown = self._get_drawdown(cumulative_returns)

        stats = self._get_equity_stats(cumulative_returns, drawdown)
        stats.index = [f'{name} BnH' for name in stats.index]

        evolution = pd.DataFrame({
            'EquityCurve BnH': cumulative_returns,
            'Drawdown BnH': drawdown
        })

        return stats, evolution
    
    def _get_strategy_returns(self) -> pd.Series:

        df = self.df.copy()

        entry_positions = df.index.searchsorted(self.trades['EntryTime']) + 1
        exit_positions  = df.index.searchsorted(self.trades['ExitTime']) + 1

        exit_positions = np.minimum(exit_positions, len(df))
        entry_positions = np.minimum(entry_positions, len(df) - 1)

        in_market = np.zeros(len(df), dtype=bool)
        
        for entry_pos, exit_pos in zip(entry_positions, exit_positions):
            if entry_pos < exit_pos:
                in_market[entry_pos:exit_pos] = True

        df['AssetReturns'] = df['Close'].pct_change().fillna(0)
        sign = 1 if self.market_side == 'long' else -1
        df['ReturnPct'] = np.where(in_market, sign * df['AssetReturns'], 0.0)

        df.iloc[entry_positions, df.columns.get_loc('ReturnPct')] -= self.commission
        df.iloc[exit_positions - 1, df.columns.get_loc('ReturnPct')] -= self.commission

        return df.loc[:, 'ReturnPct']
    
    def _get_portfolio_returns(self) -> pd.Series:

        dfs = self.df.copy()
        assets_returns = []
        for asset, df in dfs.items():
            trades = self.trades.loc[self.trades['Asset'] == asset]
            entry_positions = df.index.searchsorted(trades['EntryTime']) + 1
            exit_positions  = df.index.searchsorted(trades['ExitTime']) + 1
            in_market = np.zeros(len(df), dtype=bool)
            
            for entry_pos, exit_pos in zip(entry_positions, exit_positions):
                if entry_pos < exit_pos:
                    in_market[entry_pos:exit_pos] = True

            df['AssetReturns'] = df['Close'].pct_change().fillna(0)
            sign = 1 if self.market_side == 'long' else -1
            df['ReturnPct'] = np.where(in_market, sign * df['AssetReturns'], 0.0)

            df.iloc[entry_positions, df.columns.get_loc('ReturnPct')] -= self.commission
            df.iloc[exit_positions - 1, df.columns.get_loc('ReturnPct')] -= self.commission

            asset_returns = df.loc[:, 'ReturnPct']
            asset_returns.name = asset
            assets_returns.append(asset_returns)

        return pd.concat(assets_returns, axis=1).fillna(0).mul(self.weights).sum(axis=1)

    def _get_cumulative_returns(self, pct_returns: pd.Series) -> pd.Series:
        return (pct_returns + 1).cumprod() - 1

    def _get_drawdown(self, cumulative_returns: pd.Series) -> pd.Series:
        equity_curve = cumulative_returns + 1
        equity_cumulative_max = equity_curve.cummax()
        return (equity_curve - equity_cumulative_max) / equity_cumulative_max.replace(0, 1)

    def _get_returns_stats(self, pct_returns: pd.Series) -> pd.Series:
        positive_returns = pct_returns[pct_returns > 0]
        negative_returns = pct_returns[pct_returns < 0]
        return pd.Series({
            'Start': self.trades['EntryTime'].min(),
            'End': self.trades['ExitTime'].max(),
            'Number Of Trades': pct_returns.count(),
            'Profit Factor': self._get_profit_factor(positive_returns, negative_returns, factor_type='sum'),
            'Avg Profit Factor': self._get_profit_factor(positive_returns, negative_returns, factor_type='mean'),
            'Win Rate': self._get_win_rate(pct_returns),
            'Win Loss Ratio': self._get_win_loss_ratio(positive_returns, negative_returns),
            'Avg Positive Return': round(positive_returns.mean(), 4),
            'Avg Negative Return': round(negative_returns.mean(), 4),
            'Expectancy': self._get_expectancy(pct_returns),
            'Max Return': round(pct_returns.max(), 4),
            'Min Return': round(pct_returns.min(), 4),
            'Std Returns': round(pct_returns.std(), 4)
        })
    
    def _get_profit_factor(self, positive_returns: pd.Series, negative_returns: pd.Series, factor_type: str) -> float:
        if factor_type == 'sum':
            denom = np.abs(negative_returns.sum()) or 1
            return (positive_returns.sum() / denom).round(2)
        elif factor_type == 'mean':
            denom = np.abs(negative_returns.mean()) or 1
            return (positive_returns.mean() / denom).round(2)
    
    def _get_win_rate(self, pct_returns: pd.Series) -> float:
        denom = pct_returns.count() or 1
        return (pct_returns[pct_returns > 0].count() / denom).round(4)
    
    def _get_win_loss_ratio(self, positive_returns: pd.Series, negative_returns: pd.Series) -> float:
        denom = negative_returns.count() or 1
        return (positive_returns.count() / denom).round(2)
    
    def _get_expectancy(self, pct_returns: pd.Series) -> float:
        win_rate = self._get_win_rate(pct_returns)
        avg_win  = pct_returns[pct_returns > 0].mean() or 0
        avg_loss = np.abs(pct_returns[pct_returns < 0].mean()) or 0
        return round(avg_win * win_rate - avg_loss * (1 - win_rate), 4)
    
    def _get_equity_stats(self, cumulative_returns: pd.Series, drawdown: pd.Series) -> pd.Series:
        return pd.Series({
            'Returns': cumulative_returns.iloc[-1].round(4),
            'Max Drawdown': round(drawdown.min(), 4),
            'Avg Drawdown': round(drawdown.mean(), 4)
        })

    def _check_weights(self, weights: Union[pd.Series, None]) -> pd.Series:

        invalid_weights = (
            (weights is None) or
            (isinstance(weights, pd.Series) and (weights.empty))
        )
        incomplete_weights = (
            isinstance(weights, pd.Series) and
            (weights.sum() != 1)
        )

        if invalid_weights:
            weights = pd.Series(1 / len(self.df), index=list(self.df.keys()))
        
        if incomplete_weights:
            weights = pd.Series(weights / weights.sum(), index=weights.index)

        return weights
    
    def _format_stats(self, stats: pd.Series) -> pd.Series:
        
        stats_ordering = [
            'Start', 'End',
            'Returns', 'Returns BnH',
            'Max Drawdown', 'Max Drawdown BnH',
            'Avg Drawdown', 'Avg Drawdown BnH',
            'Number Of Trades', 'Win Rate', 'Win Loss Ratio',
            'Profit Factor', 'Avg Profit Factor',
            'Avg Positive Return', 'Avg Negative Return', 'Expectancy',
            'Max Return', 'Min Return', 'Std Returns'
        ]

        return stats[stats_ordering]
