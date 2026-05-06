## Algorithmic Trading Lab

Backtesting + walk-forward optimization lab for systematic trading research (crypto/stocks/forex). The codebase is organized as a small Python package (`lab`) with clear layers: **data → features → strategy blueprint → engine → stats/plots**.

### Quickstart

Install dependencies:

```bash
pip install -r requirements.txt
```

Load data and run a backtest:

```python
import pandas as pd

from lab import AssetsLoader, AssetTest, VectorizedBlueprint, TechnicalAnalysis


class SmaCross(VectorizedBlueprint):
    def __init__(self, data: pd.DataFrame, fast: int = 20, slow: int = 50) -> None:
        super().__init__(data=data)
        self.fast = fast
        self.slow = slow

    def on_start(self) -> None:
        ta = TechnicalAnalysis(self.data)
        fast = ta.ma.SMA('Close', self.fast)
        slow = ta.ma.SMA('Close', self.slow)
        self.long_entry = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        self.long_exit = (fast < slow) & (fast.shift(1) >= slow.shift(1))


df = AssetsLoader(asset='BTC', market='crypto').time_bars(timeframe='hour', freq=1)

tester = AssetTest(strategy=SmaCross, market_side='long', commission=0.001)
trades, stats, evolution = tester.bt_strategy_run(df, fast=20, slow=50)

print(stats)
print(trades.head())
```

### Where is the data stored?

- **Local parquet data** lives in `src/database/<market>/<ASSET>.parquet` (e.g. `src/database/crypto/BTC.parquet`).
- That folder is intentionally **gitignored** so your repo stays lightweight.

### Project structure (post-refactor)

```
Algorithmic_Trading_Lab/
├── requirements.txt
├── README.md
└── src/
    ├── database/                 # Local parquet data (gitignored)
    └── lab/
        ├── __init__.py           # Public exports (import surface)
        ├── data/
        │   ├── loader.py         # AssetsLoader (load/resample bars)
        │   ├── scraper.py        # AssetsScraper (fetch & store parquet)
        │   └── split.py          # WalkForwardSplit, PurgeSplit
        ├── engine/
        │   ├── blueprint.py      # SequentialBlueprint, VectorizedBlueprint
        │   ├── engine.py         # AssetTest, PortfolioTest
        │   ├── optimizers.py     # OptimizationModels (Optuna)
        │   ├── simulations.py    # TradeSimulations
        │   └── statistics.py     # TradeStatistics
        ├── plot/
        │   ├── plot_asset.py     # AssetPlot
        │   └── plot_strategy.py  # StrategyPlot
        ├── strategies/           # Research notebooks (examples)
        │   └── *.ipynb
        └── technical/
            ├── moving_average.py
            ├── technical_analysis.py
            ├── swing_points.py
            ├── trend_lines.py
            └── candlestick_patterns.py
```

### Core concepts

#### Strategies are “blueprints”

You implement strategies by subclassing one of:

- **`VectorizedBlueprint`**: you define `long_entry/long_exit/short_entry/short_exit` as boolean Series over the full history; `run()` builds signals and a trades DataFrame.
- **`SequentialBlueprint`**: you implement bar-by-bar logic (`on_tick`) and can use position sizing, leverage, and optional SL/TP functions.

Both live in `src/lab/engine/blueprint.py` and are exported from `lab` for convenient imports.

#### Engines orchestrate backtests + walk-forward optimization

The high-level runners are:

- **`AssetTest`**: single-asset backtest, optimization, and walk-forward (`ft_optimize`).
- **`PortfolioTest`**: run the same strategy across a dict of assets and aggregate results/metrics.

Both live in `src/lab/engine/engine.py` and are exported from `lab`.

### Data layer

- **`AssetsScraper`** (`src/lab/data/scraper.py`): fetches minute data and stores/updates parquet files (Binance for crypto, Polygon for stocks/forex).
- **`AssetsLoader`** (`src/lab/data/loader.py`): loads parquet and can resample/transform bars (time/volume/dollar/Heiken-Ashi/rolling).

### Optimization

`OptimizationModels` (`src/lab/engine/optimizers.py`) wraps Optuna and supports multiple samplers (TPE, CMA-ES, QMC, random, grid, brute-force) plus optional pruning. `AssetTest.bt_strategy_optimize(...)` and `AssetTest.ft_optimize(...)` are the typical entry points.

### Statistics & plots

- **`TradeStatistics`** (`src/lab/engine/statistics.py`): computes KPI Series + an `evolution` DataFrame (strategy + buy-and-hold equity curves/drawdowns). If your OHLCV DataFrame has `df.attrs['timeframe']` and `df.attrs['freq']`, it will also compute annualized metrics.
- **`AssetPlot`** and **`StrategyPlot`** (`src/lab/plot/*`): helper plotting utilities for asset returns and strategy performance.

