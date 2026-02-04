from typing import Dict, Tuple, Union

import pandas as pd
import numpy as np

class TradeStatistics:

    def __init__(
            self,
            trades: pd.DataFrame,
            df: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
            market_side: str,
            commission: float = 0.0
        ) -> None:
        
        self.trades = trades
        self.df = df
        self.market_side = market_side
        self.commission = commission

    def bt_stats(self) -> Tuple[pd.Series, pd.DataFrame]:

        st_stats, st_evolution = self._strategy_performance()
        bnh_stats, bnh_evolution = self._buy_hold_performance()

        stats = pd.concat([st_stats, bnh_stats], axis=0)
        evolution = pd.concat([st_evolution, bnh_evolution], axis=1).dropna()

        return stats, evolution

    def _strategy_performance(self) -> Tuple[pd.Series, pd.DataFrame]:

        pct_returns = self.trades['ReturnPct']
        pct_returns_equity = self._get_strategy_returns()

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
    
    def _get_strategy_returns(self) -> pd.Series:

        df = self.df.copy()
        df['AssetReturns'] = df['Close'].pct_change().fillna(0)

        entry_positions = df.index.searchsorted(self.trades['EntryTime']) + 1
        exit_positions  = df.index.searchsorted(self.trades['ExitTime']) + 1
        in_market = np.zeros(len(df), dtype=bool)
        
        for entry_pos, exit_pos in zip(entry_positions, exit_positions):
            if entry_pos < exit_pos:
                in_market[entry_pos:exit_pos] = True

        sign = 1 if self.market_side == 'long' else -1
        df['ReturnPct'] = np.where(in_market, sign * df['AssetReturns'], 0.0)

        df.iloc[entry_positions, df.columns.get_loc('ReturnPct')] -= self.commission
        df.iloc[exit_positions - 1, df.columns.get_loc('ReturnPct')] -= self.commission

        return df.loc[:, 'ReturnPct']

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
            'Profit Factor': positive_returns.sum() / np.abs(negative_returns.sum()),
            'Avg Profit Factor': positive_returns.mean() / np.abs(negative_returns.mean()),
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
            'Max Drawdown': drawdown.min(),
            'Avg Drawdown': drawdown.mean()
        })

    def _format_stats(self, stats: pd.Series) -> pd.Series:
        pass