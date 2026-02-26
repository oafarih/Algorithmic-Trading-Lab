# Algorithmic Trading Lab

A comprehensive, back-testing and forward-testing framework for algorithmic trading strategies. Built with Python, this library provides powerful tools for developing, testing, and optimizing trading strategies across multiple asset classes including cryptocurrencies, stocks, and forex.

### Core Components

- **Database** (`database/`): Market data storage used by **AssetsLoader** and **AssetsScraper**. Subfolders `crypto/`, `stocks/`, `forex/` contain per-asset parquet files (e.g. `BTC.parquet`, `AAPL.parquet`, `EURUSD.parquet`).

- **Data** (`src/lab/data/`): Load, resample, and split market data.
  - `loader.py`: **AssetsLoader** — time/volume/dollar bars (parquet, etc.)
  - `scraper.py`: **AssetsScraper** — data scraping
  - `split/purge.py`: **PurgeSplit** — train/test splitting with purge
  - `split/walk_forward.py`: **WalkForwardSplit** — walk-forward windows

- **Technical** (`src/lab/technical/`): Indicators and pattern recognition.
  - `technical_analysis.py`: **TechnicalAnalysis** — RSI, ATR, ADX, MACD, Bollinger, etc.
  - `moving_average.py`: **MovingAverage** — MA types (SMA, EMA, HMA, ALMA, …)
  - `swing_points.py`: **SwingPoints** — swing detection and retracement
  - `candlestick_patterns.py`: **CandlePatterns** — candlestick pattern recognition

- **Strategy** (`src/lab/strategy/`): Signal generation and position logic.
  - `blueprint.py`: **StrategyBase** (iterative, bar-by-bar), **StrategyVectBase** (vectorized signals)
  - `strategies.py`: **SwingStrategyVect**

- **Engine** (`src/lab/engine/`): Back-testing, Forward-testing and optimization.
  - `asset.py`: **AssetTest** — single-asset run, optimize, walk-forward
  - `portfolio.py`: **PortfolioTest** — multi-asset runs and aggregation
  - `optimizers.py`: **OptimizationModels** — parameter tuning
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
│           └── candlestick_patterns.py # CandlePatterns
├── setup.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── AGENTS.md
├── .env
```

## Architecture Overview

At a high level, the lab follows a **data → features → strategy → engine → statistics** pipeline:

- **Data layer**: `AssetsScraper` pulls raw minute bars from Binance/Polygon into `database/` as parquet files, and `AssetsLoader` loads them back as OHLCV DataFrames and optionally resamples them into time/volume/dollar bars.
- **Feature layer**: `MovingAverage` and `TechnicalAnalysis` compute a large library of indicators, while `SwingPoints` and `CandlePatterns` derive higher-level swing labels and candlestick structures.
- **Strategy layer**: Strategies inherit from `StrategyBase` (iterative) or `StrategyVectBase` (vectorized) and transform OHLCV+features into entry/exit signals or trades; `SwingStrategyVect` is a concrete example built on swing-point retracements and moving averages.
- **Engine layer**: `AssetTest` and `PortfolioTest` coordinate back-tests, forward-tests and walk-forward optimizations using `WalkForwardSplit` (and optionally `PurgeSplit`), `OptimizationModels` for hyperparameter search, and `TradeStatistics` for KPIs and equity curves.

The diagram below summarizes the main relationships:

```mermaid
flowchart LR
  database["database (parquet)"]
  loader[AssetsLoader]
  scraper[AssetsScraper]
  splitters[WalkForwardSplit & PurgeSplit]
  movingAvg[MovingAverage]
  tech[TechnicalAnalysis]
  swingPoints[SwingPoints]
  candles[CandlePatterns]
  stratBase[StrategyBase]
  stratVect[StrategyVectBase]
  swingStrat[SwingStrategyVect]
  assetTest[AssetTest]
  portfolioTest[PortfolioTest]
  optimizers[OptimizationModels]
  stats[TradeStatistics]

  database --> loader
  database --> scraper
  loader --> splitters
  loader --> tech
  tech --> swingPoints
  tech --> candles
  movingAvg --> tech
  swingPoints --> swingStrat
  candles --> swingStrat
  stratVect --> swingStrat
  swingStrat --> assetTest
  swingStrat --> portfolioTest
  assetTest --> stats
  portfolioTest --> stats
  assetTest --> optimizers
  portfolioTest --> optimizers
  optimizers --> assetTest
  optimizers --> portfolioTest
```

## Detailed Module Documentation

### Data (`src/lab/data/`)

#### `loader.py` – `AssetsLoader`

`AssetsLoader` loads OHLCV data for a single asset from `database/<market>/` (where `<market>` is one of `crypto`, `stocks`, `forex`) and exposes it as a `DataFrame` in `self.df` with the asset name stored in `df.attrs['name']`. It validates the `market` argument and raises a clear error if the parquet file for the requested asset does not exist. Once loaded, it can transform the raw minute bars into several bar types:

- **`time_bars(timeframe='minute', freq=1)`**: resamples the index into calendar-based bars (year, quarter, month, week, day, hour, minute) using OHLCV aggregations.
- **`volume_bars(n_mean=50, volume_threshold=0)`**: builds bars by accumulating volume until a target threshold is reached, then aggregates OHLCV per volume bucket.
- **`dollar_bars(n_mean=50, dollar_threshold=0)`**: analogous to `volume_bars` but based on dollar volume (price × volume), with logic to drop a final underfilled bucket.
- **`heiken_ashi_bars(timeframe='minute', freq=1)`**: first creates time bars and then converts them to Heiken-Ashi OHLC.
- **`dynamic_bars(timeframe, freq)`**: groups over components of the `DateTimeIndex` (minute/hour/day/month/quarter/year) to create custom non-uniform time aggregations.
- **`rolling_bars(freq)`**: uses rolling windows over the raw series to compute bar-level OHLCV over the last `freq` candles.

For `stocks` and `forex`, `_fill_missing_bars` can be used to fill gaps with flat (0% return) bars, enforcing weekday trading and basic session filtering (e.g. US stock hours).

#### `scraper.py` – `AssetsScraper`

`AssetsScraper` is responsible for **getting data into the `database/` folder**. It takes a `market` (`'crypto'`, `'stocks'`, `'forex'`), creates `database/<market>/` if needed, and discovers existing assets via `get_market_assets()`, which scans existing `<asset>.parquet` files. It then uses:

- **Binance (`Client`)** for `crypto`, with:
  - `get_data_binance(...)` for fetching 1‑minute OHLCV between start/end dates.
  - `store_data_binance(...)` and `store_all_binance_data(...)` to incrementally append and deduplicate local parquet files.
  - async equivalents (`store_data_binance_async`, `store_all_binance_data_async`) for faster bulk updates.
- **Polygon (`RESTClient`)** for `stocks` and `forex`, with:
  - `get_data_polygon(...)` for fetching minute bars.
  - `store_data_polygon(...)` and `store_all_polygon_data(...)` to backfill and update local parquet files in batches, with simple rate limiting.

The high-level `store()` method chooses the appropriate provider based on `market` and updates all assets in that market.

#### `split/walk_forward.py` – `WalkForwardSplit`

`WalkForwardSplit(df, tf='month', n_train=4, n_test=1, anchored=False, validation=False)` is a generator that converts a time-indexed `DataFrame` into **rolling train/test (and optionally validation) windows**. It:

- Uses a calendar frequency (`tf` in `{year, month, week, day, hour, minute}`) to build a series of boundary timestamps.
- Yields:
  - `(train_idx, test_idx)` if `validation=False`, or
  - `(train_idx, val_idx, test_idx)` if `validation=True`,
  where each element is a `DatetimeIndex` over the original data.
- Supports **anchored** training (always starting at the first index) as well as sliding training windows.

`AssetTest` and `PortfolioTest` use `WalkForwardSplit` as the default splitter for walk-forward optimization.

#### `split/purge.py` – `PurgeSplit`

`PurgeSplit(df, n_splits=5, embargo=False, validation=False)` is an index-based splitter designed to **reduce look‑ahead bias** by inserting gaps (“purging”) between train, validation and test segments. It:

- Computes a step size `n // n_splits` and a purge size proportional to `1 / n_splits^2`.
- For each split, yields:
  - `(train_idx, test_idx)` (integer indices) if `validation=False`, or
  - `(train_idx, val_idx, test_idx)` if `validation=True`,
  with optional **embargo** that further excludes a buffer around the test region from training indices.

You can plug `PurgeSplit` anywhere you need more conservative time series validation with explicit purging.

### Technical (`src/lab/technical/`)

#### `moving_average.py` – `MovingAverage`

`MovingAverage` centralizes a wide range of moving average implementations that work either on a column name (e.g. `'Close'`) or directly on a `Series`. Included types are:

`SMA`, `EMA`, `WMA`, `HMA`, `DEMA`, `TEMA`, `TRIMA`, `ZLEMA`, `RMA`, `FRAMA`, `SINWMA`, `SWMA`, `SSF`, `ALMA`, `KAMA`, `VAMA`, `VWMA`, `NWMA`.

It is used extensively by `TechnicalAnalysis` to implement more complex indicators.

#### `technical_analysis.py` – `TechnicalAnalysis`

`TechnicalAnalysis` is the **feature factory** of the lab. It wraps OHLCV data plus a `MovingAverage` instance and exposes many families of indicators, all vectorized and returning `Series` or `DataFrame` objects with descriptive names. Examples include:

- **Momentum / oscillators**: `RSI`, `RSILAGUERRE`, `STOCH`, `STOCHRSI`, `MACD`, `TSI`, `CMO`, `ROC`, `DPO`, `TRIX`, `STC`, `SMI`, `MFI`, `RSI`- and return-based transforms.
- **Trend / volatility**: `ATR`, `TR`, `BBAND`, `KCHANNEL`, `DCHANNEL`, `ACCBAND`, `UI`, `RUN`, `SLOPE`, `ER`, `VHF`, `ADX`/`DMI`, `AARON`, `CHOP`, `NW_ENVELOPE`, `ABER`, `MASSI`, `THERMO`, `VORTEX`, `ICHIMOKU`, `VWAP`, etc.
- **Volume / flow**: `ADOSC`, `OBVOSC`, `VOLOSC`, `PVOLOSC`, `PVTOSC`, `KVO`, `CMF`, `EFI`, `EOM`, `BPBP`, `BASP`, `PVR`.
- **Pattern / structure**: `TDSEQ`, `FIB`, `CONSECUTIVE`, and many envelope/band‑type indicators.

These indicators are meant to be composed into strategies directly or via higher-level labelling modules such as `SwingPoints`.

#### `swing_points.py` – `SwingPoints`

`SwingPoints` builds **supervised labels around swing highs/lows** using close prices (and in one method, ATR from `TechnicalAnalysis`):

- **`swing_prominence(period)`**: uses `scipy.signal.find_peaks` with an ATR‑scaled prominence to mark significant tops (`+1`) and bottoms (`-1`), returning a `Series` of `{-1, 0, 1}`.
- **`swing_retracement(period, pct, lookahead_bias)`**: finds points where price has retraced a percentage from rolling min/max levels; can either use true swing completion (lookahead) or the first retracement instance (no lookahead).
- **`swing_window(n_past, n_future, lookahead_bias)`**: constructs labels from purely directional windows of past and future returns.

`SwingStrategyVect` uses `swing_retracement` directly to define its entry conditions.

#### `candlestick_patterns.py` – `CandlePatterns`

`CandlePatterns` implements a broad catalog of algorithmic candlestick pattern detectors operating on OHLCV data. It provides:

- **Single/dual-candle patterns**: `CDL_DOJI`, `CDL_HAMMER`, `CDL_MARUBOZU`, `CDL_SPINNING`, `CDL_PIN`, `CDL_INSIDE`, `CDL_OUTSIDE`, `CDL_ENGULFING`, `CDL_PIERCING`.
- **Multi-candle patterns**: `CDL_3ENGULFING`, `CDL_3PIERCING`, `CDL_STAR`, `CDL_ADVANCEBLOCK`, `CDL_TASUKIGAP`, `CDL_SANDWICH`, `CDL_CONS`, `CDL_LINESTR`, `CDL_3RISING`, `CDL_3FALLING`, `CDL_HIKKAKE`.
- **Structural/volume features**: `CDL_FVG` (fair value gaps with side and breakaway flags), and ordinal encoders `CDL_ORDINAL` / `CDL_ORDINAL_AMPLITUDE` for pattern mining.

Most methods return a `Series` of pattern names or a `DataFrame` of numeric features that can be used directly as inputs to trading models or labelling schemes.

### Strategy (`src/lab/strategy/`)

#### `blueprint.py` – `StrategyBase`, `StrategyVectBase`

This module defines the **base classes that all strategies inherit from**:

- **`StrategyBase`**: an **iterative, bar‑by‑bar** engine for scenarios where you want full control over position management, partial exits, SL/TP and leverage. Internally it:
  - Resets state in `_on_start`, then loops over bars calling `_on_tick` on each step.
  - Uses `_on_entry` and `_on_exit` to open/close positions and update equity, keeping track of `entry_positions` and `exit_positions`.
  - Optionally enforces stop-loss / take-profit via `_check_orders` and leverage‑aware risk via `_check_leverage`.
  - Once complete, `_on_end` force‑closes any open positions and `_get_trades` converts the equity evolution into a `trades` `DataFrame` with returns and equity curve.
- **`StrategyVectBase`**: a **vectorized** blueprint where you express your strategy as boolean entry/exit conditions over the whole history:
  - `_get_signals` combines `long_entry`, `long_exit`, `short_entry`, `short_exit` into a 1D signal `Series` (for single side) or a 2‑column `DataFrame` (`long`, `short`) for `market_side='both'`.
  - `_get_trades` and `_trades` transform signal flips into discrete trades, applying commission and building per‑trade returns and an equity curve.
  - `run()` simply calls `on_start()` (to construct entry/exit series), then `_get_signals` and `_get_trades`.

Custom strategies are expected to **inherit from one of these bases** and, at minimum, implement an `on_start()` method that defines the entry/exit series (for `StrategyVectBase`) or any custom per‑bar state (for subclasses that mimic `StrategyBase`’s lifecycle).

#### `strategies.py` – `SwingStrategyVect`

`SwingStrategyVect` is a concrete example strategy:

- It **inherits from `StrategyVectBase`**, so it benefits from the generic vectorized trade construction and commission handling.
- Its constructor accepts OHLCV data plus optional hyperparameters via `**kwargs`:
  - `period_swing`, `period_ma`, `period_stop`, `pct_entry`.
- In `on_start()` it composes other modules:
  - Uses `SwingPoints(df).swing_retracement(period_swing, pct_entry, lookahead_bias=False)` to label swing retracements.
  - Uses `MovingAverage(df).EMA(period_ma)` to define a trend filter.
  - Builds a trailing stop as a rolling min/max of `Close` over `period_stop`, shifted by one bar.
- From these, it defines `long_entry`, `long_exit`, `short_entry`, and `short_exit`; `StrategyVectBase.run()` then turns these conditions into `trades` and `signals`.

This class is intended as both a **ready‑to‑use swing strategy** and a template for implementing your own vectorized strategies.

### Engine (`src/lab/engine/`)

#### `statistics.py` – `TradeStatistics`

`TradeStatistics` centralizes the calculation of **strategy KPIs and equity curves**. It takes:

- A `trades` `DataFrame` with at least `EntryTime`, `ExitTime`, `EntryPrice`, `ExitPrice`, `ReturnPct`.
- Either a single OHLCV `DataFrame` or a `Dict[str, DataFrame]` for portfolios.
- `market_side` (`'long'`, `'short'`, or `'both'`), `commission`, and optional asset `weights`.

Calling `bt_stats()` returns:

- A `Series` of metrics combining both strategy and buy‑and‑hold:
  - Start/end timestamps, total `Returns`, `Max Drawdown`, `Avg Drawdown`, `Number Of Trades`, `Win Rate`, `Win Loss Ratio`, `Profit Factor`, `Avg Profit Factor`, `Avg Positive/Negative Return`, `Expectancy`, `Max/Min/Std Returns`, plus `Returns BnH` and drawdown stats for the benchmark.
- An `evolution` `DataFrame` with:
  - Strategy equity curve and drawdown.
  - Buy‑and‑hold equity curve and drawdown over the same time window.

Internally it reconstructs in‑market returns by aligning each trade’s `EntryTime`/`ExitTime` to the underlying OHLCV index (for single assets or weighted portfolios), and properly handles long/short logic and commissions.

#### `optimizers.py` – `OptimizationModels`

`OptimizationModels` wraps **Optuna-based hyperparameter search** for any strategy class compatible with `StrategyBase`/`StrategyVectBase`. When you construct it, you pass:

- A strategy type (e.g. `SwingStrategyVect`).
- A search space described via keyword arguments, one per hyperparameter, where each value is a dict like:
  - `{'type': 'int', 'low': 5, 'high': 50, 'step': 1}` or
  - `{'type': 'float', 'low': 0.01, 'high': 0.5, 'log': True}` or
  - `{'type': 'categorical', 'choices': ['SMA', 'EMA']}`.

It then offers multiple optimization methods:

- Single‑objective samplers: `opt_tpe`, `opt_cmaes`, `opt_qmc`, `opt_random`, `opt_grid`, `opt_bruteforce`.
- Multi‑objective samplers: `opt_nsgaii`, `opt_nsgaiii`.
- Early‑stopped TPE: `opt_tpe_with_pruning`.

All of them share the same pattern: build an Optuna `Study`, repeatedly call a dynamically created objective that:

1. Samples hyperparameters according to the search space.
2. Runs the strategy on a dataset via `_strategy_run(...)`.
3. Converts the resulting `TradeStatistics` into a scalar objective using `fn_objective(...)` (e.g. maximizing `Returns_MaxDrawdown` or `ProfitFactor_MaxDrawdown`).

Each method returns the best parameter set (or a list of Pareto‑optimal sets for multi‑objective methods). `compare_optimizers(...)` provides a quick way to benchmark several optimizers on the same objective.

#### `asset.py` – `AssetTest`

`AssetTest` is the **single‑asset orchestrator** that glues together a strategy class, splitters, optimizers and statistics:

- The constructor takes a strategy type `strategy: Type[StrategyBase | StrategyVectBase]` and stores it as `self.st`.
- **`bt_strategy_run(data, **kwargs)`**: instantiates `self.st(data=data, **kwargs)`, calls `run()`, and if there are trades, computes statistics and equity evolution via `TradeStatistics`.
- **`bt_strategy_optimize(data, objective, optimizer, **kwargs)`**: builds an `OptimizationModels` instance around `self.st` and delegates to the chosen optimizer, returning a dict of best hyperparameters.
- **`ft_run(data, mode, objective, optimizer, train_idx, test_idx, **kwargs)`**:
  - Optimizes on the training slice using `bt_strategy_optimize`.
  - Evaluates on the test slice in either:
    - `continuous` mode: returns `(signal_test, stats_test, opt_kwargs)` where signals are aggregated into a final trade list.
    - `sequential` mode: directly returns test trades and stats.
- **`ft_optimize(data, mode, objective, optimizer, **kwargs)`**:
  - Builds walk‑forward splits via `WalkForwardSplit(data, **split_kwargs)`.
  - Iterates over splits, calling `ft_run` for each, collecting per‑window stats, signals/trades and chosen hyperparameters.
  - Reconstructs global `trades`, `stats`, `evolution`, `stats_opt` (per‑window KPIs), and `opt_kwargs` (per‑window hyperparameters).

The dependency chain is:

`AssetTest` → `WalkForwardSplit` + `OptimizationModels` + `TradeStatistics` + (your `StrategyBase`/`StrategyVectBase` subclass).

#### `portfolio.py` – `PortfolioTest`

`PortfolioTest` extends the same orchestration idea to **multiple assets**. It takes the same type of strategy class as `AssetTest`, but operates on `Dict[str, DataFrame]` instead of a single `DataFrame`:

- **`bt_strategy_run(data: Dict[str, DataFrame], **kwargs)`**:
  - Loops over each asset, builds and runs a strategy instance per asset.
  - Collects `assets_trades`, per‑asset `assets_stats`, and `assets_evolution`.
  - Concatenates per‑asset trades into a portfolio‑level trade list and computes aggregated stats/evolution via `TradeStatistics` (with inferred or user‑supplied weights).
- **`bt_strategy_optimize(...)`**: identical signature and behavior to the single‑asset version, but meant to be called with a representative asset’s data.
- **`ft_run(...)`**: like in `AssetTest`, but applied to one asset’s data at a time.
- **`ft_optimize(data: Dict[str, DataFrame], ...)`**:
  - For each asset, builds walk‑forward splits with `WalkForwardSplit`.
  - Runs optimization + test per split, then aggregates into per‑asset trades, stats and evolution.
  - Finally concatenates all per‑asset results into portfolio‑level `pf_trades`, `pf_stats`, `pf_evolution`, `pf_stats_opt`, and `pf_opt_kwargs`, and computes global stats/evolution with `TradeStatistics`.

Both `AssetTest` and `PortfolioTest` rely on a **shared contract**:

- The strategy type must implement `run()` like `StrategyBase`/`StrategyVectBase`.
- `TradeStatistics` must be able to interpret the resulting `trades` and underlying OHLCV data to compute KPIs consistently across single‑asset and portfolio tests.

