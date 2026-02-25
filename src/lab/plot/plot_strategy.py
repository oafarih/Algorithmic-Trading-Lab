import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick

class StrategyPlot:

    def __init__(self, trades: pd.DataFrame, evolution: pd.DataFrame) -> None:
        self.trades = trades
        self.evolution = evolution
    
    def plot_equity_curve(self, log: bool = False) -> None:
        strategy_curve = self.evolution['EquityCurve']
        asset_curve = self.evolution['EquityCurve BnH']
        
        if log:
            strategy_curve = (strategy_curve + 1).apply(np.log)
            asset_curve = (asset_curve + 1).apply(np.log)

        plt.figure(figsize=(12, 6))
        plt.plot(strategy_curve.index, strategy_curve, label='Strategy EquityCurve', color='tab:red')
        plt.plot(asset_curve.index, asset_curve, label='Asset EquityCurve', color='tab:blue')
        plt.title("Strategy & Asset Equity Curves")
        plt.xlabel("Date")
        plt.ylabel("Equity")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()
    
    def plot_trades(self, log: bool = False) -> None:
        asset_curve = self.evolution['EquityCurve BnH']
        
        if log:
            asset_curve = (asset_curve + 1).apply(np.log)

        plt.figure(figsize=(12, 6))
        plt.plot(asset_curve.index, asset_curve, label='Asset Equity Curve', color='tab:blue')

        entry_times = pd.to_datetime(self.trades['EntryTime'])
        entry_values = asset_curve.reindex(entry_times).values
        plt.scatter(entry_times, entry_values, color='green', marker='^', label='Entry', zorder=5)

        exit_times = pd.to_datetime(self.trades['ExitTime'])
        exit_values = asset_curve.reindex(exit_times).values
        plt.scatter(exit_times, exit_values, color='red', marker='v', label='Exit', zorder=5)

        plt.title("Asset Equity Curve with Strategy Entries & Exits")
        plt.xlabel("Date")
        plt.ylabel("Equity")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()
    
    def plot_drawdown(self) -> None:
        strategy_drawdown = self.evolution['Drawdown']
        asset_drawdown = self.evolution['Drawdown BnH']

        plt.figure(figsize=(12, 4))
        plt.fill_between(strategy_drawdown.index, strategy_drawdown, 0, color='tab:blue', alpha=0.5)
        plt.fill_between(asset_drawdown.index, asset_drawdown, 0, color='tab:red', alpha=0.5)
        plt.title("Strategy & Asset Drawdown")
        plt.xlabel("Date")
        plt.ylabel("Drawdown")
        plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_returns_distribution(self) -> None:
        strategy_returns = self.trades['ReturnPct']

        plt.figure(figsize=(10, 5))
        sns.histplot(strategy_returns, bins=50, kde=True, color='tab:blue')
        plt.title("Distribution of Strategy Returns")
        plt.xlabel("Returns")
        plt.ylabel("Frequency")
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()