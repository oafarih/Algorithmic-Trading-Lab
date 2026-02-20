# Algorithmic Trading Lab

A comprehensive, back-testing and forward-testing framework for algorithmic trading strategies. Built with Python, this library provides powerful tools for developing, testing, and optimizing trading strategies across multiple asset classes including cryptocurrencies, stocks, and forex.

### Core Components

- **Database** (`database/`): Market data storage used by **AssetsLoader** and **AssetsScraper**. Subfolders `crypto/`, `stocks/`, `forex/` contain per-asset parquet files (e.g. `BTC.parquet`).

- **Data** (`src/lab/data/`): Load, resample, and split market data.
  - `loader.py`: **AssetsLoader** — time/volume/dollar/Heiken Ashi bars (parquet, CSV, etc.)
  - `scraper.py`: **AssetsScraper** — data scraping
  - `resampling.py`: **DynamicResample**, **RollingResample** — bar resampling
  - `split/purge.py`: **PurgeSplit** — train/test splitting with purge
  - `split/walk_forward.py`: **WalkForwardSplit** — walk-forward windows

- **Technical** (`src/lab/technical/`): Indicators and pattern recognition.
  - `technical_analysis.py`: **TechnicalAnalysis** — RSI, ATR, ADX, MACD, Bollinger, etc.
  - `moving_average.py`: **MovingAverage** — 18+ MA types (SMA, EMA, HMA, ALMA, …)
  - `swing_points.py`: **SwingPoints** — swing detection and retracement
  - `candlestick_patterns.py`: **CandlePatterns** — candlestick pattern recognition
  - `indicator_filter.py`: **IndicatorFilter** — indicator filtering utilities

- **Strategy** (`src/lab/strategy/`): Signal generation and position logic.
  - `blueprint.py`: **StrategyBase** (iterative, bar-by-bar), **StrategyVectBase** (vectorized signals)
  - `strategies.py`: **MomentumPctAtr**, **MomentumPctAdx**, **SwingStrategyVect**, **DynamicDCA**, **TurtleTrader**, **MomentumPctAtrDC**, **SwingStrategy**

- **Engine** (`src/lab/engine/`): Back-testing, Forward-testing and optimization.
  - `asset.py`: **AssetTest** — single-asset run, optimize, walk-forward
  - `portfolio.py`: **PortfolioTest** — multi-asset runs and aggregation
  - `optimizers.py`: **OptimizationModels** — genetic-algorithm parameter tuning
  - `statistics.py`: **TradeStatistics** — returns, drawdown, win rate, profit factor, etc.

## Project Structure

```
Algorithmic_Trading_Lab/
├── database/                    # Market data (parquet); used by AssetsLoader, AssetsScraper
│   ├── crypto/                  # e.g. BTC.parquet, ETH.parquet
│   ├── stocks/                  # e.g. AAPL.parquet, MSFT.parquet
│   └── forex/                   # e.g. EURUSD.parquet, USDJPY.parquet
├── src/
│   └── lab/
│       ├── __init__.py          # Package exports (loaders, strategies, engine, technical)
│       ├── data/
│       │   ├── loader.py        # AssetsLoader
│       │   ├── resampling.py    # DynamicResample, RollingResample
│       │   ├── scraper.py       # AssetsScraper
│       │   └── split/
│       │       ├── walk_forward.py   # WalkForwardSplit
│       │       └── purge.py          # PurgeSplit
│       ├── engine/
│       │   ├── asset.py              # AssetTest — single-asset test
│       │   ├── portfolio.py          # PortfolioTest — multi-asset test
│       │   ├── optimizers.py         # OptimizationModels
│       │   └── statistics.py         # TradeStatistics
│       ├── strategy/
│       │   ├── blueprint.py    # StrategyBase, StrategyVectBase
│       │   └── strategies.py   # Built-in strategies
│       └── technical/
│           ├── technical_analysis.py   # TechnicalAnalysis
│           ├── moving_average.py       # MovingAverage 
│           ├── swing_points.py         # SwingPoints
│           ├── candlestick_patterns.py # CandlePatterns
│           └── indicator_filter.py     # IndicatorFilter
├── setup.py
├── requirements.txt
├── README.md
├── AGENTS.md
├── .env
```
