from typing import Dict, Optional, Tuple, Union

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
            weights: Union[pd.Series, None] = None,
            risk_free_rate: float = 0.0
        ) -> None:
        """
        Initialize with trades and price data for strategy and buy-and-hold stats.

        Parameters
        ----------
        trades : pd.DataFrame
            Trades DataFrame with EntryTime, ExitTime, EntryPrice, ExitPrice, ReturnPct.
        df : Union[pd.DataFrame, Dict[str, pd.DataFrame]]
            OHLCV data (single DataFrame or dict of DataFrames for portfolio).
            If the DataFrame(s) have attrs 'timeframe' and 'freq', annualized metrics use them.
        market_side : str
            'long', 'short', or 'both'.
        commission : float, optional
            Commission per trade (default 0.0).
        weights : Union[pd.Series, None], optional
            Asset weights for portfolio (default None).
        risk_free_rate : float, optional
            Annual risk-free rate for Sharpe/Sortino (default 0.0).
        """
        self.trades = trades
        self.df = df
        self.market_side = market_side
        self.commission = commission
        self.weights = self._check_weights(weights)
        self.risk_free_rate = risk_free_rate
        self._periods_per_year = self._get_periods_per_year_from_df()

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
        """Compute strategy performance metrics and evolution curves."""
        pct_returns = self.trades['ReturnPct']

        if isinstance(self.df, pd.DataFrame):
            pct_returns_equity = self._get_strategy_returns()
        
        elif isinstance(self.df, dict):
            pct_returns_equity = self._get_portfolio_returns()

        cumulative_returns = self._get_cumulative_returns(pct_returns_equity)
        drawdown = self._get_drawdown(cumulative_returns)

        stats = pd.concat([
            self._get_equity_stats(cumulative_returns, drawdown, pct_returns_equity),
            self._get_returns_stats(pct_returns)
        ], axis=0)

        evolution = pd.DataFrame({
            'EquityCurve': cumulative_returns,
            'Drawdown': drawdown
        })

        return stats, evolution
    
    def _buy_hold_performance(self) -> Tuple[pd.Series, pd.DataFrame]:
        """Compute buy-and-hold performance metrics and evolution curve."""
        if isinstance(self.df, pd.DataFrame):
            pct_returns = self.df['Close'].pct_change().dropna()
        
        elif isinstance(self.df, dict):
            dfs = self.df.copy()
            assets_returns = []
            for asset, df in dfs.items():
                asset_returns = df['Close'].pct_change().dropna()
                asset_returns.name = asset
                assets_returns.append(asset_returns)

            pct_returns = pd.concat(assets_returns, axis=1).fillna(0).mul(self.weights).sum(axis=1)

        pct_returns = pct_returns.loc[pct_returns.index >= min(self.trades['EntryTime'])]
        cumulative_returns = self._get_cumulative_returns(pct_returns)
        drawdown = self._get_drawdown(cumulative_returns)

        stats = self._get_equity_stats(cumulative_returns, drawdown, None)
        stats.index = [f'{name} BnH' for name in stats.index]

        evolution = pd.DataFrame({
            'EquityCurve BnH': cumulative_returns,
            'Drawdown BnH': drawdown
        })
        evolution = evolution.loc[evolution.index >= min(self.trades['EntryTime'])]

        return stats, evolution
    
    def _get_strategy_returns(self) -> pd.Series:
        """Return bar-level strategy returns with commissions applied."""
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
        """Return weighted portfolio bar-level returns."""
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
        """Return cumulative returns from periodic returns."""
        return (pct_returns + 1).cumprod() - 1

    def _get_drawdown(self, cumulative_returns: pd.Series) -> pd.Series:
        """Return drawdown series from cumulative returns."""
        equity_curve = cumulative_returns + 1
        equity_cumulative_max = equity_curve.cummax()
        return (equity_curve - equity_cumulative_max) / equity_cumulative_max.replace(0, 1)

    def _get_returns_stats(self, pct_returns: pd.Series) -> pd.Series:
        """Return trade-based stats (win rate, profit factor, expectancy, etc.)."""
        positive_returns = pct_returns[pct_returns > 0]
        negative_returns = pct_returns[pct_returns < 0]
        consec_stats = self._get_consecutive_stats(pct_returns)
        stats = pd.Series({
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
        return pd.concat([stats, consec_stats])
    
    def _get_consecutive_stats(self, pct_returns: pd.Series) -> pd.Series:
        """Return consecutive win/loss streak statistics."""
        win_loss = pct_returns.apply(lambda x: 1 if x > 0 else -1 if x < 0 else 0)
        streaks = (win_loss != win_loss.shift()).cumsum() * (win_loss != 0)
        wl_groups = pd.DataFrame({'win_loss': win_loss, 'streak_id': streaks})
        nonzero = wl_groups[wl_groups['win_loss'] != 0]
        
        if nonzero.empty:
            return pd.Series({
                "Avg Consec Win": 0.0,
                "Avg Consec Loss": 0.0,
                "Max Consec Win": 0.0,
                "Max Consec Loss": 0.0,
            })
        
        streak_signs = nonzero.groupby("streak_id")['win_loss'].first()
        streak_lengths = nonzero.groupby("streak_id")['win_loss'].size()
        win_lengths = streak_lengths[streak_signs == 1]
        loss_lengths = streak_lengths[streak_signs == -1]
        
        avg_consec_win = win_lengths.mean() if not win_lengths.empty else 0.0
        avg_consec_loss = loss_lengths.mean() if not loss_lengths.empty else 0.0
        max_consec_win = win_lengths.max() if not win_lengths.empty else 0.0
        max_consec_loss = loss_lengths.max() if not loss_lengths.empty else 0.0
        return pd.Series({
            "Avg Consec Win": round(avg_consec_win, 2),
            "Avg Consec Loss": round(avg_consec_loss, 2),
            "Max Consec Win": int(max_consec_win),
            "Max Consec Loss": int(max_consec_loss),
        })

    def _get_profit_factor(self, positive_returns: pd.Series, negative_returns: pd.Series, factor_type: str) -> float:
        """Return profit factor (sum or mean of wins over abs losses)."""
        if factor_type == 'sum':
            denom = np.abs(negative_returns.sum()) or 1
            return (positive_returns.sum() / denom).round(2)
        elif factor_type == 'mean':
            denom = np.abs(negative_returns.mean()) or 1
            return (positive_returns.mean() / denom).round(2)
    
    def _get_win_rate(self, pct_returns: pd.Series) -> float:
        """Return win rate (fraction of winning trades)."""
        denom = pct_returns.count() or 1
        return (pct_returns[pct_returns > 0].count() / denom).round(4)
    
    def _get_win_loss_ratio(self, positive_returns: pd.Series, negative_returns: pd.Series) -> float:
        """Return ratio of number of winning trades to losing trades."""
        denom = negative_returns.count() or 1
        return (positive_returns.count() / denom).round(2)
    
    def _get_expectancy(self, pct_returns: pd.Series) -> float:
        """Return expectancy (expected return per trade)."""
        win_rate = self._get_win_rate(pct_returns)
        avg_win  = pct_returns[pct_returns > 0].mean() or 0
        avg_loss = np.abs(pct_returns[pct_returns < 0].mean()) or 0
        return round(avg_win * win_rate - avg_loss * (1 - win_rate), 4)
    
    def _get_equity_stats(
            self,
            cumulative_returns: pd.Series,
            drawdown: pd.Series,
            pct_returns_bar: Optional[pd.Series] = None
        ) -> pd.Series:
        """Return equity stats: returns, drawdowns, and optional annualized metrics and ratios."""
        total_return = cumulative_returns.iloc[-1]
        max_dd = drawdown.min()
        stats = pd.Series({
            'Returns': round(total_return, 4),
            'Max Drawdown': round(max_dd, 4),
            'Avg Drawdown': round(drawdown.mean(), 4)
        })

        if self._periods_per_year is not None and pct_returns_bar is not None and len(pct_returns_bar) > 0:
            ann_ret, ann_vol = self._get_annualized_return_and_volatility(total_return, pct_returns_bar)
            sharpe = self._get_sharpe_ratio(ann_ret or 0.0, ann_vol or 0.0)
            sortino = self._get_sortino_ratio(ann_ret or 0.0, pct_returns_bar)
            calmar = self._get_calmar_ratio(ann_ret or 0.0, max_dd)

            extra = {
                'Annualized Return': round(ann_ret, 4) if ann_ret is not None else None,
                'Annualized Volatility': round(ann_vol, 4) if ann_vol is not None else None,
                'Sharpe Ratio': round(sharpe, 4),
                'Sortino Ratio': round(sortino, 4),
                'Calmar Ratio': round(calmar, 4)
            }
            stats = pd.concat([stats, pd.Series({k: v for k, v in extra.items() if v is not None})])

        return stats

    def _get_annualized_return_and_volatility(
            self,
            total_return: float,
            pct_returns_bar: pd.Series
        ) -> Tuple[Optional[float], Optional[float]]:
        """Return (annualized return, annualized volatility) from total return and bar-level returns."""
        if self._periods_per_year is None or len(pct_returns_bar) == 0:
            return None, None
        n_periods = len(pct_returns_bar)
        annualized_return = (1 + total_return) ** (self._periods_per_year / n_periods) - 1
        period_vol = pct_returns_bar.std()
        annualized_vol = (period_vol * np.sqrt(self._periods_per_year)
                          if np.isfinite(period_vol) and period_vol > 0 else 0.0)
        return annualized_return, annualized_vol

    def _get_sharpe_ratio(self, annualized_return: float, annualized_volatility: float) -> float:
        """Return annualized Sharpe ratio (excess return per unit of volatility)."""
        if annualized_volatility <= 0:
            return 0.0
        return (annualized_return - self.risk_free_rate) / annualized_volatility

    def _get_sortino_ratio(self, annualized_return: float, pct_returns_bar: pd.Series) -> float:
        """Return annualized Sortino ratio (excess return per unit of downside volatility)."""
        if self._periods_per_year is None or len(pct_returns_bar) == 0:
            return 0.0
        downside_returns = pct_returns_bar[pct_returns_bar < 0]
        downside_vol = downside_returns.std() if len(downside_returns) > 0 else 0.0
        annualized_downside_vol = (downside_vol * np.sqrt(self._periods_per_year)
                                  if np.isfinite(downside_vol) and downside_vol > 0 else 0.0)
        if annualized_downside_vol <= 0:
            return 0.0
        return (annualized_return - self.risk_free_rate) / annualized_downside_vol

    def _get_calmar_ratio(self, annualized_return: float, max_drawdown: float) -> float:
        """Return Calmar ratio (annualized return over absolute max drawdown)."""
        if max_drawdown == 0:
            return 0.0
        return annualized_return / abs(max_drawdown)
    
    def _get_periods_per_year_from_df(self) -> Optional[float]:
        """Infer periods per year from OHLCV attrs (timeframe, freq)."""
        if isinstance(self.df, pd.DataFrame):
            ref = self.df
        else:
            ref = next(iter(self.df.values())) if self.df else None
        if ref is None:
            return None
        timeframe = ref.attrs.get('timeframe')
        if timeframe is None:
            return None
        freq = ref.attrs.get('freq', 1)
        return self._periods_per_year(timeframe, freq)

    def _check_weights(self, weights: Union[pd.Series, None]) -> pd.Series:
        """Validate and normalize weights; default to equal weights if missing."""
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
        """Order and return stats according to predefined stat order."""
        stats_ordering = [
            'Start', 'End',
            'Returns', 'Returns BnH',
            'Annualized Return',
            'Max Drawdown', 'Max Drawdown BnH',
            'Avg Drawdown', 'Avg Drawdown BnH',
            'Annualized Volatility',
            'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio',
            'Number Of Trades', 'Win Rate', 'Win Loss Ratio',
            'Profit Factor', 'Avg Profit Factor',
            'Avg Positive Return', 'Avg Negative Return', 'Expectancy',
            'Max Return', 'Min Return', 'Std Returns',
            'Avg Consec Win', 'Avg Consec Loss', 'Max Consec Win', 'Max Consec Loss',
        ]

        existing = [s for s in stats_ordering if s in stats.index]
        return stats[existing]
    
    @staticmethod
    def _periods_per_year(timeframe: str, freq: int = 1) -> float:
        """Return number of bars per year for 24/7 data (e.g. crypto)."""
        if timeframe == 'minute':
            return 365.25 * 24 * 60 / freq
        if timeframe == 'hour':
            return 365.25 * 24 / freq
        if timeframe == 'day':
            return 365.25 / freq
        if timeframe == 'week':
            return 365.25 / (7 * freq)
        if timeframe == 'month':
            return 12 / freq
        if timeframe == 'quarter':
            return 4 / freq
        if timeframe == 'year':
            return 1 / freq
        raise ValueError(f"Unknown timeframe: {timeframe}")
