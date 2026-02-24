import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick
import plotly.graph_objects as go
import plotly.express as px

class AssetPlot:

    def __init__(self, data: pd.DataFrame) -> None:
        self.data = data

    def plot_returns_heatmap(self, freq: str = "monthly") -> None:
        """
        Plot a heatmap of asset returns.

        Parameters
        ----------
        freq : {"monthly", "weekly"}
            Aggregation frequency for the returns.
        """
        if freq not in {"monthly", "weekly"}:
            raise ValueError("freq must be 'monthly' or 'weekly'")

        if freq == "monthly":
            returns_df = (
                self.data['Close'].resample('ME').last()
                .pct_change().dropna().to_frame(name='Return')
            )
            returns_df['Year'] = returns_df.index.year
            returns_df['Month'] = returns_df.index.month

            heatmap_data = returns_df.pivot(
                index='Year',
                columns='Month',
                values='Return'
            ).sort_index(axis=1)

            plt.figure(figsize=(12, 6))
            sns.heatmap(
                heatmap_data,
                annot=True,
                fmt=".2%",
                cmap='RdYlGn',
                center=0,
                linewidths=0.5,
                cbar_kws={'label': 'Monthly Return'}
            )
            plt.title(f"Monthly Returns Heatmap for {self.data.attrs['name']}")
            plt.xlabel("Month")
            plt.ylabel("Year")
            plt.xticks(
                ticks=np.arange(12) + 0.5,
                labels=[
                    'Jan', 'Feb', 'Mar',
                    'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep',
                    'Oct', 'Nov', 'Dec'
                ],
                rotation=0
            )
        else:
            returns_df = (
                self.data['Close'].resample('W-SUN').last()
                .pct_change().dropna().to_frame(name='Return')
            )

            iso_calendar = returns_df.index.isocalendar()
            returns_df['Year'] = iso_calendar.year
            returns_df['Week'] = iso_calendar.week

            heatmap_data = returns_df.pivot(
                index='Year',
                columns='Week',
                values='Return'
            ).sort_index(axis=1)

            plt.figure(figsize=(14, 6))
            sns.heatmap(
                heatmap_data,
                annot=False,
                fmt=".2%",
                cmap='RdYlGn',
                center=0,
                linewidths=0.2,
                cbar_kws={'label': 'Weekly Return'}
            )
            plt.title(f"Weekly Returns Heatmap for {self.data.attrs['name']}")
            plt.xlabel("Week of Year")
            plt.ylabel("Year")

            weeks = heatmap_data.columns.to_list()
            plt.xticks(
                ticks=np.arange(len(weeks)) + 0.5,
                labels=weeks,
                rotation=0
            )

        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

    def plot_returns_distribution(self, freq: str = "weekly") -> None:
        """
        Plot a histogram of returns.

        Parameters
        ----------
        freq : {"daily", "weekly"}
            Aggregation frequency for the returns.
        """
        if freq not in {"daily", "weekly"}:
            raise ValueError("freq must be 'daily' or 'weekly'")

        if freq == "daily":
            returns = self.data['Close'].pct_change().dropna()
            title = f"Distribution of Daily Returns for {self.data.attrs['name']}"
            xlabel = "Daily Return"
        else:
            returns = (
                self.data['Close'].resample('W-SUN').last()
                .pct_change().dropna()
            )
            title = f"Distribution of Weekly Returns for {self.data.attrs['name']}"
            xlabel = "Weekly Return"

        plt.figure(figsize=(10, 5))
        sns.histplot(returns, bins=50, kde=True, color='tab:blue')
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Frequency")
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_cumulative_returns(self, log: bool = True) -> None:
        returns = self.data['Close'].pct_change().fillna(0.0)
        if log:
            cumulative_returns = (1 + returns).cumprod().apply(np.log)
        else:
            cumulative_returns = (1 + returns).cumprod() - 1

        plt.figure(figsize=(12, 5))
        plt.plot(cumulative_returns.index, cumulative_returns, color='tab:blue', linewidth=1.4)
        plt.title(f"Cumulative Returns for {self.data.attrs['name']}")
        plt.xlabel("Date")
        plt.ylabel("Cumulative Return")
        plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_drawdown_underwater(self) -> None:
        close = self.data['Close']
        running_max = close.cummax()
        drawdown = close / running_max - 1.0

        plt.figure(figsize=(12, 4))
        plt.fill_between(drawdown.index, drawdown, 0, color='tab:red', alpha=0.5)
        plt.title(f"Drawdown (Underwater) Plot for {self.data.attrs['name']}")
        plt.xlabel("Date")
        plt.ylabel("Drawdown")
        plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_rolling_volatility(self, window: int = 30, annualization_factor: int = 365) -> None:
        returns = self.data['Close'].pct_change()
        rolling_vol = returns.rolling(window).std() * np.sqrt(annualization_factor)

        plt.figure(figsize=(12, 4))
        plt.plot(rolling_vol.index, rolling_vol, color='tab:purple')
        plt.title(
            f"{window}-Day Rolling Annualized Volatility for {self.data.attrs['name']}"
        )
        plt.xlabel("Date")
        plt.ylabel("Volatility")
        plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_rolling_sharpe_ratio(self, window: int = 30, risk_free_rate: float = 0.03, annualization_factor: int = 365) -> None:
        returns = self.data['Close'].pct_change().dropna()
        excess_returns = returns - risk_free_rate / annualization_factor
        rolling_mean = excess_returns.rolling(window).mean()
        rolling_std = excess_returns.rolling(window).std()
        rolling_sharpe = np.sqrt(annualization_factor) * (rolling_mean / rolling_std)

        plt.figure(figsize=(12, 4))
        plt.plot(rolling_sharpe.index, rolling_sharpe, color='tab:green')
        plt.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
        plt.title(f"{window}-Day Rolling Sharpe Ratio for {self.data.attrs['name']}")
        plt.xlabel("Date")
        plt.ylabel("Sharpe Ratio")
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_returns_autocorrelation(self, max_lag: int = 30) -> None:
        returns = self.data['Close'].pct_change().dropna()
        lags = np.arange(1, max_lag + 1)
        autocorr_values = [returns.autocorr(lag=lag) for lag in lags]

        plt.figure(figsize=(10, 4))
        plt.bar(lags, autocorr_values, color='tab:orange', width=0.8)
        plt.axhline(0, color='black', linewidth=0.8)
        plt.title(f"Autocorrelation of Daily Returns for {self.data.attrs['name']}")
        plt.xlabel("Lag (days)")
        plt.ylabel("Autocorrelation")
        plt.grid(True, axis='y', linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_price_with_moving_averages(self, short_window: int = 50, long_window: int = 200) -> None:
        close = self.data['Close']
        ma_short = close.rolling(short_window).mean()
        ma_long = close.rolling(long_window).mean()

        plt.figure(figsize=(12, 6))
        plt.plot(close.index, close, label='Close', color='black', linewidth=1.2)
        plt.plot(ma_short.index, ma_short, label=f'{short_window}-day MA', color='tab:blue')
        plt.plot(ma_long.index, ma_long, label=f'{long_window}-day MA', color='tab:orange')
        plt.title(f"Price with Moving Averages for {self.data.attrs['name']}")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.show()

    def plot_price_and_volume(self) -> None:
        fig, (ax_price, ax_vol) = plt.subplots(
            2, 1, figsize=(12, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]}
        )

        ax_price.plot(self.data.index, self.data['Close'], color='tab:blue', label='Close')
        ax_price.set_title(f"Price and Volume for {self.data.attrs['name']}")
        ax_price.set_ylabel("Price")
        ax_price.grid(True, linestyle='--', alpha=0.4)
        ax_price.legend()

        returns = self.data['Close'].pct_change().fillna(0)
        colors = np.where(returns >= 0, 'tab:green', 'tab:red')
        ax_vol.bar(self.data.index, self.data['Volume'], color=colors)
        ax_vol.set_ylabel("Volume")
        ax_vol.grid(True, linestyle='--', alpha=0.4)

        plt.xlabel("Date")
        plt.tight_layout()
        plt.show()
