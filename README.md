# Algorithmic Trading Lab

A comprehensive back-testing and forward-testing framework for algorithmic trading strategies. Built with Python, this library provides powerful tools for developing, testing, and optimizing trading strategies across multiple asset classes including cryptocurrencies, stocks, and forex.

## Table of Contents

- [Core Components](#core-components)
- [Project Structure](#project-structure)
- [Architecture Overview](#architecture-overview)
- [Data](#data-srclabdata)
  - [AssetsLoader](#loaderpy--assetsloader)
  - [AssetsScraper](#scraperpy--assetsscraper)
  - [WalkForwardSplit](#splitpy--walkforwardsplit)
  - [PurgeSplit](#splitpy--purgesplit)
- [Technical](#technical-srclabtechnical)
  - [MovingAverage](#moving_averagepy--movingaverage)
  - [TechnicalAnalysis](#technical_analysispy--technicalanalysis)
  - [SwingPoints](#swing_pointspy--swingpoints)
  - [TrendLine](#trend_linespy--trendline)
  - [CandlePatterns](#candlestick_patternspy--candlepatterns)
- [Strategy](#strategy-srclabstrategy)
  - [StrategyBase and StrategyVectBase](#blueprintpy--strategybase-strategyvectbase)
  - [Built-in Strategies](#strategiespy--built-in-strategies)
- [Engine](#engine-srclabengine)
  - [TradeStatistics](#statisticspy--tradestatistics)
  - [TradeSimulations](#simulationspy--tradesimulations)
  - [OptimizationModels](#optimizerspy--optimizationmodels)
  - [AssetTest](#assetpy--assettest)
  - [PortfolioTest](#portfoliopy--portfoliotest)
- [Batch execution (run.py)](#batch-execution-runpy--parallel-tests)

---

## Core Components

| Package | Location | Key Classes | Purpose |
|---------|----------|-------------|---------|
| **Database** | `database/` | -- | Market data storage (`crypto/`, `stocks/`, `forex/`) as per-asset parquet files |
| **Data** | `src/lab/data/` | `AssetsLoader`, `AssetsScraper`, `WalkForwardSplit`, `PurgeSplit` | Load, resample, scrape and split market data |
| **Technical** | `src/lab/technical/` | `TechnicalAnalysis`, `MovingAverage`, `SwingPoints`, `TrendLine`, `CandlePatterns` | Indicators, moving averages, swing detection, trend lines, candlestick patterns |
| **Strategy** | `src/lab/strategy/` | `StrategyBase`, `StrategyVectBase`, built-in strategies | Base classes and ready-to-use signal generation |
| **Engine** | `src/lab/engine/` | `AssetTest`, `PortfolioTest`, `OptimizationModels`, `TradeStatistics`, `TradeSimulations` | Back-testing, forward-testing, optimization, KPIs and resampling simulations |

---

## Project Structure

```
Algorithmic_Trading_Lab/
├── database/                    # Market data (parquet); used by AssetsLoader, AssetsScraper
│   ├── crypto/                  # e.g. BTC.parquet, ETH.parquet
│   ├── stocks/                  # e.g. AAPL.parquet, MSFT.parquet
│   └── forex/                   # e.g. EURUSD.parquet, USDJPY.parquet
├── src/
│   ├── run.py                   # Parallel batch runner (joblib) for multi-strategy/asset/timeframe tests
│   └── lab/
│       ├── __init__.py          # Package exports
│       ├── data/
│       │   ├── loader.py        # AssetsLoader
│       │   ├── scraper.py       # AssetsScraper
│       │   └── split.py         # WalkForwardSplit, PurgeSplit
│       ├── engine/
│       │   ├── asset.py              # AssetTest
│       │   ├── portfolio.py          # PortfolioTest
│       │   ├── optimizers.py         # OptimizationModels
│       │   ├── statistics.py         # TradeStatistics
│       │   └── simulations.py        # TradeSimulations
│       ├── strategy/
│       │   ├── blueprint.py          # StrategyBase, StrategyVectBase
│       │   └── strategies.py         # Built-in strategies
│       └── technical/
│           ├── technical_analysis.py # TechnicalAnalysis
│           ├── moving_average.py     # MovingAverage
│           ├── swing_points.py       # SwingPoints
│           ├── trend_lines.py        # TrendLine
│           └── candlestick_patterns.py # CandlePatterns
├── setup.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── AGENTS.md
└── .env
```

---

## Architecture Overview

At a high level, the lab follows a **data → features → strategy → engine → statistics** pipeline:

1. **Data layer** -- `AssetsScraper` pulls raw minute bars from Binance/Polygon into `database/` as parquet files, and `AssetsLoader` loads them back as OHLCV DataFrames and optionally resamples them into time/volume/dollar bars.
2. **Feature layer** -- `MovingAverage` and `TechnicalAnalysis` compute a large library of indicators, while `SwingPoints`, `TrendLine` and `CandlePatterns` derive swing labels, support/resistance trend lines, and candlestick structures.
3. **Strategy layer** -- Strategies inherit from `StrategyBase` (iterative) or `StrategyVectBase` (vectorized) and transform OHLCV + features into entry/exit signals or trades. The library includes built-in strategies in `strategies.py`, all built on the blueprint classes.
4. **Engine layer** -- `AssetTest` and `PortfolioTest` coordinate back-tests, forward-tests and walk-forward optimizations using `WalkForwardSplit` (and optionally `PurgeSplit`), `OptimizationModels` for hyperparameter search, and `TradeStatistics` for KPIs and equity curves.

```mermaid
flowchart LR
  database["Database (OHLCV)"]
  loader[AssetsLoader]
  scraper[AssetsScraper]
  splitter[WalkForwardSplit & PurgeSplit]
  tech[TechnicalAnalysis & MovingAverage & SwingPoints & TrendLine & CandlePatterns]
  stratBase[StrategyBase & StrategyVectBase]
  strat[CustomStrategy]
  test[AssetTest & PortfolioTest]
  optimizers[OptimizationModels]
  stats[TradeStatistics]
  simulations[TradeSimulations]

  scraper --> database
  database --> loader
  loader --> test
  loader --> tech
  stratBase --> strat
  tech --> strat
  strat --> test
  optimizers --> test
  stats --> test
  simulations --> test
  splitter --> test
```

---

## Data (`src/lab/data/`)

### `loader.py` -- `AssetsLoader`

`AssetsLoader` loads OHLCV data for a single asset from `database/<market>/` (where `<market>` is one of `crypto`, `stocks`, `forex`) and exposes it as a `DataFrame` in `self.df` with the asset name in `df.attrs['name']`. It validates the `market` argument and raises a clear error if the parquet file for the requested asset does not exist. For time-based bars, the loader sets `df.attrs['timeframe']` and `df.attrs['freq']` on the returned DataFrame (e.g. `'minute'`/`5` for 5-minute bars). These attrs are used downstream by `TradeStatistics` to compute timeframe-aware annualized metrics.

Once loaded, it can transform the raw minute bars into several bar types:

| Method | Description |
|--------|-------------|
| `time_bars(timeframe, freq)` | Calendar-based resampling (year, quarter, month, week, day, hour, minute) with standard OHLCV aggregation |
| `volume_bars(n_mean, volume_threshold)` | Groups bars by cumulative traded volume, aggregating OHLCV per volume bucket |
| `dollar_bars(n_mean, dollar_threshold)` | Groups by cumulative dollar volume (price x volume), dropping the last underfilled bucket |
| `heiken_ashi_bars(timeframe, freq)` | Creates time bars first, then converts them to Heiken-Ashi OHLC |
| `dynamic_bars(timeframe, freq)` | Custom grouping over `DateTimeIndex` components for variable-frequency bars |
| `rolling_bars(freq)` | Rolling-window bars with max/min/sum aggregation over the last `freq` candles |

For `stocks` and `forex`, `_fill_missing_bars` fills gaps with flat (0% return) bars, enforcing weekday trading and basic session filtering (e.g. US stock hours).

### `scraper.py` -- `AssetsScraper`

`AssetsScraper` is responsible for **getting data into the `database/` folder**. It takes a `market` (`'crypto'`, `'stocks'`, `'forex'`), creates `database/<market>/` if needed, and discovers existing assets via `get_market_assets()`, which scans existing `<asset>.parquet` files.

**Binance (`Client`)** -- used for `crypto`:
- `get_data_binance(...)` fetches 1-minute OHLCV between start/end dates.
- `store_data_binance(...)` and `store_all_binance_data(...)` incrementally append and deduplicate local parquet files.
- Async equivalents (`store_data_binance_async`, `store_all_binance_data_async`) are available for faster bulk updates.

**Polygon (`RESTClient`)** -- used for `stocks` and `forex`:
- `get_data_polygon(...)` fetches minute bars.
- `store_data_polygon(...)` and `store_all_polygon_data(...)` backfill and update local parquet files in batches, with simple rate limiting.

The high-level `store()` method chooses the appropriate provider based on `market` and updates all assets in that market.

### `split.py` -- `WalkForwardSplit`

`WalkForwardSplit(df, tf='month', n_train=4, n_test=1, anchored=False, validation=False)` is a generator that converts a time-indexed `DataFrame` into **rolling train/test (and optionally validation) windows**.

- Uses a calendar frequency (`tf` in `{year, month, week, day, hour, minute}`) to build boundary timestamps.
- Yields `(train_idx, test_idx)` or `(train_idx, val_idx, test_idx)` as `DatetimeIndex` objects.
- Supports **anchored** training (always starting at the first index) as well as sliding training windows.

`AssetTest` and `PortfolioTest` use `WalkForwardSplit` as the default splitter for walk-forward optimization.

### `split.py` -- `PurgeSplit`

`PurgeSplit(df, n_splits=5, embargo=False, validation=False)` is an index-based splitter designed to **reduce look-ahead bias** by inserting gaps ("purging") between train, validation and test segments.

- Computes a step size `n // n_splits` and a purge size proportional to `1 / n_splits^2`.
- Yields `(train_idx, test_idx)` or `(train_idx, val_idx, test_idx)` as integer index arrays.
- Optional **embargo** further excludes a buffer around the test region from training indices.

---

## Technical (`src/lab/technical/`)

### `moving_average.py` -- `MovingAverage`

`MovingAverage` centralizes a wide range of moving average implementations that work either on a column name (e.g. `'Close'`) or directly on a `Series`:

| MA | Full Name |
|----|-----------|
| `SMA` | Simple Moving Average |
| `EMA` | Exponential Moving Average |
| `WMA` | Weighted Moving Average |
| `HMA` | Hull Moving Average |
| `DEMA` | Double Exponential Moving Average |
| `TEMA` | Triple Exponential Moving Average |
| `TRIMA` | Triangular Moving Average |
| `ZLEMA` | Zero-Lag Exponential Moving Average |
| `RMA` | Regularized Moving Average |
| `FRAMA` | Fractal Adaptive Moving Average |
| `SINWMA` | Sine Weighted Moving Average |
| `SWMA` | Symmetric Weighted Moving Average |
| `SSF` | Ehler's Super Smoother Filter |
| `ALMA` | Arnaud Legoux Moving Average |
| `KAMA` | Kaufman Adaptive Moving Average |
| `VAMA` | Volume Adjusted Moving Average |
| `VWMA` | Volume Weighted Moving Average |
| `NWMA` | Nadaraya-Watson Moving Average |

### `technical_analysis.py` -- `TechnicalAnalysis`

`TechnicalAnalysis` is the **feature factory** of the lab. It wraps OHLCV data plus a `MovingAverage` instance and exposes many families of indicators, all vectorized and returning `Series` or `DataFrame` objects with descriptive names:

**Momentum / Oscillators**
`RSI`, `RSILAGUERRE`, `STOCH`, `STOCHRSI`, `MACD`, `TSI`, `CMO`, `ROC`, `DPO`, `TRIX`, `STC`, `SMI`, `MFI`, `UO`, `PSL`, `RVGI`, `KDJ`, `WILLR`, `BOP`

**Trend / Volatility**
`ATR`, `TR`, `ADX`, `DMI`, `AARON`, `CHOP`, `VORTEX`, `VHF`, `RUN`, `SLOPE`, `ER`, `INERTIA`, `TTMT`, `ICHIMOKU`, `BBAND`, `KCHANNEL`, `DCHANNEL`, `ACCBAND`, `ABER`, `CSKP`, `NW_ENVELOPE`, `FIB`, `UI`, `MASSI`, `THERMO`, `PDIST`, `VWAP`

**Volume / Flow**
`ADOSC`, `OBVOSC`, `VOLOSC`, `PVOLOSC`, `PVTOSC`, `KVO`, `CMF`, `EFI`, `EOM`, `BPBP`, `BASP`, `PVR`, `WCP`

**Pattern / Structure**
`TDSEQ`, `CONSECUTIVE`, `SQUEEZE`, `BIAS`, `CFO`, `CG`, `COPC`, `QSTICK`, `VBM`, `PGO`, `ERI`, `CCI`, `AO`, `BRAR`, `RETURN`, `CUMRETURN`

### `swing_points.py` -- `SwingPoints`

`SwingPoints` builds **supervised labels around swing highs/lows** using close prices (and in one method, ATR from `TechnicalAnalysis`):

| Method | Description |
|--------|-------------|
| `swing_prominence(period)` | Peak/valley detection via `scipy.signal.find_peaks` with ATR-scaled prominence. Returns `+1` (top), `-1` (bottom), `0` (neutral). |
| `swing_retracement(period, pct, lookahead_bias)` | Labels points where price has retraced by a percentage from rolling min/max. Supports lookahead and non-lookahead modes. |
| `swing_window(n_past, n_future, lookahead_bias)` | Purely sign-based rolling window detection over past and future price differences. |
| `swing_directional(pct, lookahead_bias)` | Labels swing points using Directional Change (DC): a percentage threshold defines tops and bottoms. With lookahead, labels on the extreme bar; without, on the bar when the change is confirmed. Returns `+1` (top), `-1` (bottom), `0` (none). |
| `swing_pips(n_pips, dist_measure)` | Detects perceptually important points (PIPs) via iterative selection. `dist_measure`: 1 = Euclidean, 2 = Perpendicular, 3 = Vertical distance. Returns a Series of 0s and 1s where 1 marks an important point. |

### `trend_lines.py` -- `TrendLine`

`TrendLine` fits **rolling support and resistance trend lines** over OHLC data using pivot-based slope optimization. It takes a DataFrame with at least `Close` (and `High`/`Low` when `fit_type='high_low'`), a `lookback` window size, and `fit_type` (`'close'` or `'high_low'`). Support/resistance lines are constrained so support lies on or below the data and resistance on or above; slopes are optimized to minimize sum of squared errors while respecting those constraints.

| Method / Parameter | Description |
|--------------------|-------------|
| `__init__(data, lookback, fit_type='close')` | `data`: OHLC DataFrame. `lookback`: rolling window length. `fit_type`: `'close'` fits on close only; `'high_low'` uses Low for support and High for resistance. |
| `fit()` | Computes rolling support and resistance for each bar. Returns `(df_slope, df_fit)`: `df_slope` has columns `support_slope`, `resist_slope`; `df_fit` has `support_line`, `resist_line` (line value at the current bar of each window), index-aligned to the input. |

### `candlestick_patterns.py` -- `CandlePatterns`

`CandlePatterns` implements a broad catalog of algorithmic candlestick pattern detectors operating on OHLCV data:

**Single / Dual-Candle Patterns**
`CDL_DOJI`, `CDL_HAMMER`, `CDL_MARUBOZU`, `CDL_SPINNING`, `CDL_PIN`, `CDL_INSIDE`, `CDL_OUTSIDE`, `CDL_ENGULFING`, `CDL_PIERCING`

**Multi-Candle Patterns**
`CDL_3ENGULFING`, `CDL_3PIERCING`, `CDL_STAR`, `CDL_ADVANCEBLOCK`, `CDL_TASUKIGAP`, `CDL_SANDWICH`, `CDL_CONS`, `CDL_LINESTR`, `CDL_3RISING`, `CDL_3FALLING`, `CDL_HIKKAKE`

**Structural Features**
`CDL_FVG` (fair value gaps with side and breakaway flags), `CDL_ORDINAL` and `CDL_ORDINAL_AMPLITUDE` (ordinal pattern encoders for pattern mining)

---

## Strategy (`src/lab/strategy/`)

### `blueprint.py` -- `StrategyBase`, `StrategyVectBase`

This module defines the **base classes that all strategies inherit from**:

**`StrategyBase`** -- iterative, bar-by-bar engine for full control over position management, partial exits, SL/TP and leverage:

- Resets state in `_on_start`, then loops over bars calling `_on_tick` on each step.
- Uses `_on_entry` / `_on_exit` to open/close positions and update equity, keeping track of `entry_positions` and `exit_positions`.
- Optionally enforces stop-loss / take-profit via `_check_orders` and leverage-aware risk via `_check_leverage`.
- Once complete, `_on_end` force-closes any open positions and `_get_trades` converts the equity evolution into a `trades` `DataFrame`.

**`StrategyVectBase`** -- vectorized blueprint where you express your strategy as boolean entry/exit conditions over the whole history:

- `_get_signals` combines `long_entry`, `long_exit`, `short_entry`, `short_exit` into a 1D signal `Series` (single side) or a 2-column `DataFrame` (`long`, `short`) for `market_side='both'`.
- `_get_trades` / `_trades` transform signal flips into discrete trades, applying commission and building per-trade returns and an equity curve.
- `run()` simply calls `on_start()` (to construct entry/exit series), then `_get_signals` and `_get_trades`.

Custom strategies **inherit from one of these bases** and, at minimum, implement an `on_start()` method that defines the entry/exit series.

### `strategies.py` -- Built-in Strategies

The lab ships with **built-in strategies** in `strategies.py`. They are all built on the classes in `blueprint.py` (`StrategyBase` for iterative, bar-by-bar logic, or `StrategyVectBase` for vectorized signal generation and trade construction). You can use them as-is or as templates; the set of strategies may change as you add or remove implementations.

---

## Engine (`src/lab/engine/`)

### `statistics.py` -- `TradeStatistics`

`TradeStatistics` centralizes the calculation of **strategy KPIs and equity curves**. It takes:

- A `trades` `DataFrame` with at least `EntryTime`, `ExitTime`, `EntryPrice`, `ExitPrice`, `ReturnPct`.
- Either a single OHLCV `DataFrame` or a `Dict[str, DataFrame]` for portfolios (with optional `timeframe` and `freq` in `df.attrs` for annualization).
- `market_side` (`'long'`, `'short'`, or `'both'`), `commission`, optional asset `weights`, and optional `risk_free_rate` for ratio calculations.

Calling `bt_stats()` returns:

| Output | Contents |
|--------|----------|
| `stats` (Series) | `Returns`, `Max Drawdown`, `Avg Drawdown`, `Number Of Trades`, `Win Rate`, `Win Loss Ratio`, `Profit Factor`, `Avg Profit Factor`, `Avg Positive/Negative Return`, `Expectancy`, `Max/Min/Std Returns` — plus equivalent `BnH` (buy-and-hold) metrics for returns and drawdowns only. When OHLCV has `attrs['timeframe']` and `attrs['freq']`, **strategy-only** annualized metrics are added: `Annualized Return`, `Annualized Volatility`, `Sharpe Ratio`, `Sortino Ratio`, `Calmar Ratio` (not computed for BnH). |
| `evolution` (DataFrame) | Strategy equity curve and drawdown, buy-and-hold equity curve and drawdown |

Internally it reconstructs in-market returns by aligning each trade's `EntryTime`/`ExitTime` to the underlying OHLCV index (for single assets or weighted portfolios), infers periods-per-year from the data attrs for correct annualization across timeframes (e.g. 5min, 1h, 1d), and properly handles long/short logic and commissions.

### `simulations.py` -- `TradeSimulations`

`TradeSimulations` provides **resampling and simulation methods** for assessing the robustness of strategy results. It takes a `trades` DataFrame (with at least a `ReturnPct` column) and offers three distinct approaches to generating synthetic return sequences, plus a method to compute KPIs across all simulations at once.

| Method | Technique | Description |
|--------|-----------|-------------|
| `permutation_returns(n)` | Permutation resampling | Shuffles observed returns **without replacement**, preserving the exact set of values while breaking temporal ordering. Tests whether path-dependent statistics (drawdown, streaks) are driven by trade sequencing. |
| `bootstrap_returns(n_simulations, sample_size)` | Bootstrap resampling | Samples observed returns **with replacement**, allowing values to repeat or be omitted. Useful for estimating confidence intervals around strategy statistics (mean return, Sharpe ratio). |
| `monte_carlo_returns(n_simulations, sample_size, dist)` | Monte Carlo simulation | Generates **synthetic returns** from a fitted parametric distribution (`'normal'`, `'laplace'`, or `'student_t'`). Unlike the other methods, simulated values are not constrained to observed data. |
| `simulation_stats(df_returns)` | KPI computation | Takes any DataFrame returned by the above methods and computes the same KPIs as `TradeStatistics` (Returns, Max Drawdown, Win Rate, Profit Factor, Expectancy, etc.) for each simulation column, fully vectorized. |

Each generation method returns a `DataFrame` where every column is one simulated return series (`perm_0`, `boot_0`, `mc_0`, ...). `simulation_stats` then returns a `DataFrame` with one row per simulation and columns for each KPI, enabling percentile analysis, p-value computation and confidence interval estimation.

### `optimizers.py` -- `OptimizationModels`

`OptimizationModels` wraps **Optuna-based hyperparameter search** for any strategy class compatible with `StrategyBase`/`StrategyVectBase`. When you construct it, you pass:

- A strategy type (e.g. `EMACrossoverADX`).
- A search space described via keyword arguments, where each value is a dict:

```python
OptimizationModels(
    strategy=EMACrossoverADX,
    period_fast  = {'type': 'int',   'low': 5,    'high': 50},
    period_slow  = {'type': 'int',   'low': 20,   'high': 200},
    adx_threshold= {'type': 'float', 'low': 15.0, 'high': 40.0},
)
```

Available optimization methods:

| Method | Best For |
|--------|----------|
| `opt_tpe` | General-purpose, most recommended |
| `opt_cmaes` | Continuous parameter spaces |
| `opt_qmc` | Better coverage than random |
| `opt_random` | Baselines, high-dimensional spaces |
| `opt_grid` | Small search spaces, reproducibility |
| `opt_bruteforce` | Very small discrete spaces |
| `opt_tpe_with_pruning` | Fast -- stops bad trials early |

All methods share the same pattern: build an Optuna `Study`, repeatedly call a dynamically created objective that samples hyperparameters, runs the strategy via `_strategy_run(...)`, and converts `TradeStatistics` into a scalar score via `fn_objective(...)` (e.g. `Returns_MaxDrawdown`, `ProfitFactor_MaxDrawdown`).

Every optimizer returns a `Tuple[Dict[str, Any], pd.DataFrame]` -- the best parameters found and a DataFrame containing **all trial results** (trial number, objective value, and parameters for every trial), sorted by objective value descending. This allows inspection of the full optimization landscape beyond just the best result.

`compare_optimizers(...)` provides a quick way to benchmark several optimizers on the same objective.

### `asset.py` -- `AssetTest`

`AssetTest` is the **single-asset orchestrator** that glues together a strategy class, splitters, optimizers and statistics:

| Method | Description |
|--------|-------------|
| `bt_strategy_run(data, **kwargs)` | Instantiates the strategy, runs it, computes stats and equity evolution via `TradeStatistics` |
| `bt_strategy_optimize(data, objective, optimizer, **kwargs)` | Builds `OptimizationModels` around the strategy and delegates to a chosen optimizer, returning `(best_params, trials_df)` |
| `ft_run(data, mode, objective, optimizer, train_idx, test_idx, **kwargs)` | Single forward-test split: optimizes on `train_idx`, evaluates on `test_idx` in `continuous` (signal roll-up) or `sequential` (trade-based) mode |
| `ft_optimize(data, mode, objective, optimizer, **kwargs)` | Full walk-forward optimization: iterates `WalkForwardSplit`, calls `ft_run` per window, aggregates global `trades`, `stats`, `evolution`, `stats_opt`, and `opt_kwargs` |

Dependency chain: `AssetTest` -> `WalkForwardSplit` + `OptimizationModels` + `TradeStatistics` + your strategy subclass.

### `portfolio.py` -- `PortfolioTest`

`PortfolioTest` extends the same orchestration to **multiple assets**, operating on `Dict[str, DataFrame]` instead of a single `DataFrame`:

| Method | Description |
|--------|-------------|
| `bt_strategy_run(data, **kwargs)` | Loops over each asset, runs the strategy per asset, collects per-asset trades/stats/evolution, then computes aggregated portfolio-level stats via `TradeStatistics` with weights |
| `bt_strategy_optimize(...)` | Identical to the single-asset version, returns `(best_params, trials_df)` |
| `ft_run(...)` | Like `AssetTest.ft_run`, applied to one asset's data at a time |
| `ft_optimize(data, ...)` | Per-asset walk-forward splits and optimization, then concatenates all results into portfolio-level `pf_trades`, `pf_stats`, `pf_evolution`, `pf_stats_opt`, `pf_opt_kwargs` |

Both `AssetTest` and `PortfolioTest` rely on a **shared contract**: the strategy type must implement `run()` (like `StrategyBase`/`StrategyVectBase`), and `TradeStatistics` must be able to interpret the resulting trades and underlying OHLCV data to compute KPIs consistently across single-asset and portfolio tests.

---

## Batch execution (`run.py` — parallel tests)

`run.py` is a **wrapper script** for running many backtests and forward tests in a **parallelized** way. It leverages **all CPU cores** on your machine (via `joblib.Parallel`) so that each combination of strategy, asset, market, timeframe, and frequency runs as a separate job.

- **`run_strategy(...)`** — For one (strategy, asset, market, timeframe, freq) configuration: loads OHLCV with `AssetsLoader.time_bars()`, runs `AssetTest.bt_strategy_optimize()` for backtest optimization, then `AssetTest.bt_strategy_run()` with the best params, writes backtest results to `results/<strategy>/<freq><timeframe>/<asset>/back_test/`, then runs walk-forward forward-test via `ft_optimize()` and writes forward-test results to `forward_test/`.
- **`main(name, asset, market, timeframe, freq)`** — Resolves the strategy from `STRATEGY_REGISTRY` by name, sets objective/optimizer/split options, and calls `run_strategy` with those defaults.
- **`if __name__ == '__main__'`** — Builds a list of jobs: every combination of (strategy, asset, market, timeframe, freq) from the registry, asset list, and timeframe/freq list. It then runs **`Parallel(n_jobs=32, backend='loky')(delayed(main)(...) for ... in jobs)`**, so up to 32 jobs run in parallel (tune `n_jobs` to match your core count). Results are written under `results/` in the structure above.

Use this script when you want to sweep strategies, assets, and timeframes in one go without running each configuration by hand; the parallelization makes full sweeps practical on multi-core machines.

