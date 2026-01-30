from typing import Union
import pandas as pd
import numpy as np

def build_equity_curve_from_trades(data: Union[pd.DataFrame, dict], trades: pd.DataFrame, log: bool = False) -> pd.Series:

    if isinstance(data, pd.DataFrame):
        returns = []
        for _, trade in trades.iterrows():
            start = trade['EntryTime']
            end = trade['ExitTime']

            if start == end:
                continue

            trade_prices = data.loc[(data.index >= start) & (data.index <= end), 'Close']
            rets = trade_prices.pct_change().dropna()
            # rets = rets * trade['PositionSize']
            # to add to StrategyBase alongside the equity (in the while loop)
            # number of open trades / max positions
            # if PositionSize not in trade.index then assume 1.0
            returns.append(rets)

        returns = pd.concat(returns).reindex(data.index).fillna(0.0)
        equity_curve = (1 + returns).cumprod()
        equity_curve = np.log(equity_curve) if log else equity_curve - 1

        return equity_curve
