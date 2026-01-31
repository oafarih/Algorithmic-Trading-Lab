from typing import Tuple

import pandas as pd

class TradeStatistics:

    def __init__(self, trades: pd.DataFrame, df: pd.DataFrame) -> None:
        
        self.trades = trades
        self.df = df

    def bt_stats(self) -> Tuple[pd.Series, pd.DataFrame]:

        st_stats, st_evolution = self._strategy_performance()
        bnh_stats, bnh_evolution = self._buy_hold_performance()

        stats = pd.concat([st_stats, bnh_stats], axis=0)
        evolution = pd.concat([st_evolution, bnh_evolution], axis=1)

        return stats, evolution

    def _strategy_performance(self) -> Tuple[pd.Series, pd.DataFrame]:

        pct_returns = self.trades.loc[:, 'ReturnPct']

        cumulative_returns = self._get_cumulative_returns(pct_returns)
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

        pct_returns = self.df.loc[
            (self.df.index >= self.trades['EntryTime'].min()) &
            (self.df.index <= self.trades['ExitTime'].max()), 'Close'
        ].pct_change().dropna()

        cumulative_returns = self._get_cumulative_returns(pct_returns)
        drawdown = self._get_drawdown(cumulative_returns)

        stats = self._get_equity_stats(cumulative_returns, drawdown)
        stats.index = [f'{name} BnH' for name in stats.index]

        evolution = pd.DataFrame({
            'EquityCurve BnH': cumulative_returns,
            'Drawdown BnH': drawdown
        })

        return stats, evolution
    
    def _get_cumulative_returns(self, pct_returns: pd.Series) -> pd.Series:
        return (pct_returns + 1).cumprod() - 1

    def _get_drawdown(self, cumulative_returns: pd.Series) -> pd.Series:
        equity_curve = cumulative_returns + 1
        equity_cumulative_max = equity_curve.cummax()
        return (equity_curve - equity_cumulative_max) / equity_cumulative_max

    def _get_returns_stats(self, pct_returns: pd.Series) -> pd.Series:
        positive_returns = pct_returns[pct_returns > 0]
        negative_returns = pct_returns[pct_returns < 0]
        return pd.Series({
            'Number Of Trades': pct_returns.count(),
            'Profit Factor': positive_returns.sum() / negative_returns.sum().abs(),
            'Avg Profit Factor': positive_returns.mean() / negative_returns.mean().abs(),
            'Win Rate': positive_returns.count() / pct_returns.count(),
            'Win Loss Ratio': positive_returns.count() / negative_returns.count(),
            'Avg Positive Return': positive_returns.mean(),
            'Avg Negative Return': negative_returns.mean(),
            'Max Return': pct_returns.max(),
            'Min Return': pct_returns.min(),
            'Std Returns': pct_returns.std()
        })
    
    def _get_equity_stats(self, cumulative_returns: pd.Series, drawdown: pd.Series) -> pd.Series:
        return pd.Series({
            'Returns': cumulative_returns.iloc[-1],
            'Max Drawdown': drawdown.max(),
            'Avg Drawdown': drawdown.mean()
        })
