# Algorithmic Trading Lab

A comprehensive back-testing and forward-testing framework for algorithmic trading strategies. Built with Python, this library provides powerful tools for developing, testing, and optimizing trading strategies across multiple asset classes including cryptocurrencies, stocks, and forex.

## Table of Contents

- [Core Components](#core-components)
- [Project Structure](#project-structure)
- [Architecture Overview](#architecture-overview)
- [Data](#data-srclabdata)
  - [AssetsLoader](#loaderpy--assetsloader)
  - [AssetsScraper](#scraperpy--assetsscraper)
  - [WalkForwardSplit](#splitwalk_forwardpy--walkforwardsplit)
  - [PurgeSplit](#splitpurgepy--purgesplit)
- [Technical](#technical-srclabtechnical)
  - [MovingAverage](#moving_averagepy--movingaverage)
  - [TechnicalAnalysis](#technical_analysispy--technicalanalysis)
  - [SwingPoints](#swing_pointspy--swingpoints)
  - [CandlePatterns](#candlestick_patternspy--candlepatterns)
- [Strategy](#strategy-srclabstrategy)
  - [StrategyBase and StrategyVectBase](#blueprintpy--strategybase-strategyvectbase)
  - [Built-in Strategies](#strategiespy--built-in-strategies)
- [Engine](#engine-srclabengine)
  - [TradeStatistics](#statisticspy--tradestatistics)
  - [OptimizationModels](#optimizerspy--optimizationmodels)
  - [AssetTest](#assetpy--assettest)
  - [PortfolioTest](#portfoliopy--portfoliotest)

---

## Core Components

| Package | Location | Key Classes | Purpose |
|---------|----------|-------------|---------|
| **Database** | `database/` | -- | Market data storage (`crypto/`, `stocks/`, `forex/`) as per-asset parquet files |
| **Data** | `src/lab/data/` | `AssetsLoader`, `AssetsScraper`, `WalkForwardSplit`, `PurgeSplit` | Load, resample, scrape and split market data |
| **Technical** | `src/lab/technical/` | `TechnicalAnalysis`, `MovingAverage`, `SwingPoints`, `CandlePatterns` | Indicators, moving averages, swing detection, candlestick patterns |
| **Strategy** | `src/lab/strategy/` | `StrategyBase`, `StrategyVectBase`, 10 built-in strategies | Base classes and ready-to-use signal generation |
| **Engine** | `src/lab/engine/` | `AssetTest`, `PortfolioTest`, `OptimizationModels`, `TradeStatistics` | Back-testing, forward-testing, optimization and KPIs |

---

## Project Structure

```
Algorithmic_Trading_Lab/
├── database/                    # Market data (parquet); used by AssetsLoader, AssetsScraper
│   ├── crypto/                  # e.g. BTC.parquet, ETH.parquet
│   ├── stocks/                  # e.g. AAPL.parquet, MSFT.parquet
│   └── forex/                   # e.g. EURUSD.parquet, USDJPY.parquet
├── src/
│   └── lab/
│       ├── __init__.py          # Package exports
│       ├── data/
│       │   ├── loader.py        # AssetsLoader
│       │   ├── scraper.py       # AssetsScraper
│       │   └── split/
│       │       ├── walk_forward.py   # WalkForwardSplit
│       │       └── purge.py          # PurgeSplit
│       ├── engine/
│       │   ├── asset.py              # AssetTest
│       │   ├── portfolio.py          # PortfolioTest
│       │   ├── optimizers.py         # OptimizationModels
│       │   └── statistics.py         # TradeStatistics
│       ├── strategy/
│       │   ├── blueprint.py          # StrategyBase, StrategyVectBase
│       │   └── strategies.py         # 10 built-in strategies
│       └── technical/
│           ├── technical_analysis.py # TechnicalAnalysis
│           ├── moving_average.py     # MovingAverage
│           ├── swing_points.py       # SwingPoints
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
2. **Feature layer** -- `MovingAverage` and `TechnicalAnalysis` compute a large library of indicators, while `SwingPoints` and `CandlePatterns` derive higher-level swing labels and candlestick structures.
3. **Strategy layer** -- Strategies inherit from `StrategyBase` (iterative) or `StrategyVectBase` (vectorized) and transform OHLCV + features into entry/exit signals or trades. The library ships with 10 built-in vectorized strategies spanning trend-following, mean-reversion, momentum and volatility breakout approaches.
4. **Engine layer** -- `AssetTest` and `PortfolioTest` coordinate back-tests, forward-tests and walk-forward optimizations using `WalkForwardSplit` (and optionally `PurgeSplit`), `OptimizationModels` for hyperparameter search, and `TradeStatistics` for KPIs and equity curves.

```mermaid
flowchart LR
  database["Database (OHLCV)"]
  loader[AssetsLoader]
  scraper[AssetsScraper]
  splitter[WalkForwardSplit & PurgeSplit]
  tech[TechnicalAnalysis & MovingAverage & CandlePatterns & SwingPoints]
  stratBase[StrategyBase & StrategyVectBase]
  strat[CustomStrategy]
  test[AssetTest & PortfolioTest]
  optimizers[OptimizationModels]
  stats[TradeStatistics]

  scraper --> database
  database --> loader
  loader --> test
  loader --> tech
  stratBase --> strat
  tech --> strat
  strat --> test
  optimizers --> test
  stats --> test
  splitter --> test
```

---

## Data (`src/lab/data/`)

### `loader.py` -- `AssetsLoader`

`AssetsLoader` loads OHLCV data for a single asset from `database/<market>/` (where `<market>` is one of `crypto`, `stocks`, `forex`) and exposes it as a `DataFrame` in `self.df` with the asset name stored in `df.attrs['name']`. It validates the `market` argument and raises a clear error if the parquet file for the requested asset does not exist.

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

### `split/walk_forward.py` -- `WalkForwardSplit`

`WalkForwardSplit(df, tf='month', n_train=4, n_test=1, anchored=False, validation=False)` is a generator that converts a time-indexed `DataFrame` into **rolling train/test (and optionally validation) windows**.

- Uses a calendar frequency (`tf` in `{year, month, week, day, hour, minute}`) to build boundary timestamps.
- Yields `(train_idx, test_idx)` or `(train_idx, val_idx, test_idx)` as `DatetimeIndex` objects.
- Supports **anchored** training (always starting at the first index) as well as sliding training windows.

`AssetTest` and `PortfolioTest` use `WalkForwardSplit` as the default splitter for walk-forward optimization.

### `split/purge.py` -- `PurgeSplit`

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

It is used extensively by `TechnicalAnalysis` to implement more complex indicators.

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

These indicators are meant to be composed into strategies directly or via higher-level labelling modules such as `SwingPoints`.

### `swing_points.py` -- `SwingPoints`

`SwingPoints` builds **supervised labels around swing highs/lows** using close prices (and in one method, ATR from `TechnicalAnalysis`):

| Method | Description |
|--------|-------------|
| `swing_prominence(period)` | Peak/valley detection via `scipy.signal.find_peaks` with ATR-scaled prominence. Returns `+1` (top), `-1` (bottom), `0` (neutral). |
| `swing_retracement(period, pct, lookahead_bias)` | Labels points where price has retraced by a percentage from rolling min/max. Supports lookahead and non-lookahead modes. |
| `swing_window(n_past, n_future, lookahead_bias)` | Purely sign-based rolling window detection over past and future price differences. |

`SwingCandleCombo` uses `swing_retracement` directly to define its entry conditions.

### `candlestick_patterns.py` -- `CandlePatterns`

`CandlePatterns` implements a broad catalog of algorithmic candlestick pattern detectors operating on OHLCV data:

**Single / Dual-Candle Patterns**
`CDL_DOJI`, `CDL_HAMMER`, `CDL_MARUBOZU`, `CDL_SPINNING`, `CDL_PIN`, `CDL_INSIDE`, `CDL_OUTSIDE`, `CDL_ENGULFING`, `CDL_PIERCING`

**Multi-Candle Patterns**
`CDL_3ENGULFING`, `CDL_3PIERCING`, `CDL_STAR`, `CDL_ADVANCEBLOCK`, `CDL_TASUKIGAP`, `CDL_SANDWICH`, `CDL_CONS`, `CDL_LINESTR`, `CDL_3RISING`, `CDL_3FALLING`, `CDL_HIKKAKE`

**Structural Features**
`CDL_FVG` (fair value gaps with side and breakaway flags), `CDL_ORDINAL` and `CDL_ORDINAL_AMPLITUDE` (ordinal pattern encoders for pattern mining)

Most methods return a `Series` of pattern names or a `DataFrame` of numeric features that can be used directly as inputs to trading models or labelling schemes.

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

All 10 strategies **inherit from `StrategyVectBase`**, sharing the same vectorized trade construction, commission handling, and `run()` interface. Each one implements `on_start()` to define `long_entry`, `long_exit`, `short_entry`, and `short_exit` conditions. They are designed as both **ready-to-use strategies** and **templates** for building your own.

| # | Strategy | Style | Timeframe | Key Indicators |
|---|----------|-------|-----------|----------------|
| 1 | `EMACrossoverADX` | Trend-following | Daily | EMA (fast/slow), ADX |
| 2 | `RSIBollingerMeanReversion` | Mean-reversion | Daily | RSI, Bollinger Bands |
| 3 | `MACDVolumeBreakout` | Momentum breakout | Hourly | MACD, Volume |
| 4 | `IchimokuCloud` | Trend-following | Daily | Ichimoku (full system) |
| 5 | `VolatilitySqueeze` | Volatility breakout | Hourly | BB/KC Squeeze, Momentum |
| 6 | `StochRSITrendFilter` | Mean-reversion | Hourly | StochRSI, EMA trend |
| 7 | `VortexATRTrend` | Trend-following | Daily | Vortex, ATR trailing stop |
| 8 | `CCIVWAPReversal` | Mean-reversion | Hourly | CCI, VWAP |
| 9 | `DualROCMomentum` | Momentum | Daily | ROC (fast/slow), EMA |
| 10 | `SwingCandleCombo` | Structural | Daily | SwingPoints, Engulfing, EMA, ATR |

<br>

> **1 -- `EMACrossoverADX`**
>
> EMA Golden/Death Cross filtered by ADX trend strength. Entry requires the fast EMA to cross the slow EMA while ADX confirms a trending market (above `adx_threshold`). Exits on the opposite crossover or when ADX drops below the threshold, cutting exposure in choppy conditions.
>
> *Parameters:* `period_fast` (20), `period_slow` (50), `period_adx` (14), `adx_threshold` (25)

> **2 -- `RSIBollingerMeanReversion`**
>
> Oversold/overbought mean-reversion confirmed by Bollinger Band tags. Long when RSI is below the oversold level *and* price touches the lower BB; exits when RSI normalizes to the mid-level or price returns to the BB midline. Short mirror image.
>
> *Parameters:* `period_rsi` (14), `rsi_low` (30), `rsi_high` (70), `rsi_mid` (50), `period_bb` (20), `scalar_bb` (2.0)

> **3 -- `MACDVolumeBreakout`**
>
> MACD signal-line crossover confirmed by above-average volume. Entry requires a bullish/bearish MACD cross with a positive/negative histogram *and* volume exceeding a rolling-mean multiplier. Exits when the histogram sign flips or MACD crosses zero.
>
> *Parameters:* `period_fast` (12), `period_slow` (26), `period_signal` (9), `period_vol` (20), `vol_multiplier` (1.5)

> **4 -- `IchimokuCloud`**
>
> Full Ichimoku Kinko Hyo system with three confirmation layers: Tenkan/Kijun cross (TK cross), price position relative to the Kumo cloud, and Chikou Span vs. historical close. All three must align for entry; exit on the opposite TK cross or when price drops inside/below the cloud.
>
> *Parameters:* `period_tenkan` (9), `period_kijun` (26), `period_senkou` (52), `period_chikou` (26)

> **5 -- `VolatilitySqueeze`**
>
> Bollinger Band / Keltner Channel squeeze followed by a momentum breakout. A "squeeze" occurs when BBs contract inside KCs (price coiling). Entry fires when the squeeze releases and momentum is directional; exit when momentum reverses or a new squeeze begins.
>
> *Parameters:* `period_bb` (20), `period_kc` (20), `period_mom` (12), `scalar_bb` (2.0), `scalar_kc` (1.5)

> **6 -- `StochRSITrendFilter`**
>
> StochRSI oversold/overbought signals filtered by a long-period EMA trend. Enters only when StochRSI is extreme *and* price is on the right side of the trend EMA, avoiding counter-trend mean-reversion. Exits when StochRSI normalizes or the trend filter flips.
>
> *Parameters:* `period_rsi` (14), `period_stoch` (14), `period_signal` (3), `stoch_low` (20), `stoch_high` (80), `stoch_exit` (55), `period_ema` (200)

> **7 -- `VortexATRTrend`**
>
> Vortex indicator crossover with an ATR-based trailing stop. Entry on a bullish/bearish vortex cross; exit on the opposite cross or when price breaches a rolling-high/low minus an ATR multiple. The ATR stop tightens automatically as the position profits.
>
> *Parameters:* `period_vortex` (14), `period_atr` (14), `atr_mult` (2.5), `period_trail` (20)

> **8 -- `CCIVWAPReversal`**
>
> CCI extreme readings filtered by VWAP position for intraday mean-reversion. Long when CCI is deeply oversold *and* price is below VWAP; exits on CCI zero-cross or when price exceeds VWAP by a target percentage. Short mirror image.
>
> *Parameters:* `period_cci` (20), `period_vwap` (20), `cci_threshold` (100), `pct_vwap` (0.005)

> **9 -- `DualROCMomentum`**
>
> Fast/Slow Rate-of-Change crossover with a long-period EMA directional bias. Entry when fast ROC crosses slow ROC in the direction of the EMA trend; exit on the opposite crossover or when price moves against the trend. Symmetric logic keeps the strategy from sitting through adverse momentum.
>
> *Parameters:* `period_roc_fast` (10), `period_roc_slow` (30), `period_ema` (100)

> **10 -- `SwingCandleCombo`**
>
> Swing-point retracements confirmed by bullish/bearish engulfing candles. Entry requires a swing retracement label *and* an engulfing pattern *and* price above/below the trend EMA. Exit on the opposite swing label or when price breaches an ATR-based trailing stop, adaptive to current volatility.
>
> *Parameters:* `period_swing` (48), `pct_entry` (0.05), `period_ma` (200), `period_atr` (14), `atr_stop_mult` (2.0), `period_trail` (20)

---

## Engine (`src/lab/engine/`)

### `statistics.py` -- `TradeStatistics`

`TradeStatistics` centralizes the calculation of **strategy KPIs and equity curves**. It takes:

- A `trades` `DataFrame` with at least `EntryTime`, `ExitTime`, `EntryPrice`, `ExitPrice`, `ReturnPct`.
- Either a single OHLCV `DataFrame` or a `Dict[str, DataFrame]` for portfolios.
- `market_side` (`'long'`, `'short'`, or `'both'`), `commission`, and optional asset `weights`.

Calling `bt_stats()` returns:

| Output | Contents |
|--------|----------|
| `stats` (Series) | `Returns`, `Max Drawdown`, `Avg Drawdown`, `Number Of Trades`, `Win Rate`, `Win Loss Ratio`, `Profit Factor`, `Avg Profit Factor`, `Avg Positive/Negative Return`, `Expectancy`, `Max/Min/Std Returns` -- plus equivalent `BnH` (buy-and-hold) metrics |
| `evolution` (DataFrame) | Strategy equity curve and drawdown, buy-and-hold equity curve and drawdown |

Internally it reconstructs in-market returns by aligning each trade's `EntryTime`/`ExitTime` to the underlying OHLCV index (for single assets or weighted portfolios), and properly handles long/short logic and commissions.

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

| Method | Type | Best For |
|--------|------|----------|
| `opt_tpe` | Single-objective | General-purpose, most recommended |
| `opt_cmaes` | Single-objective | Continuous parameter spaces |
| `opt_qmc` | Single-objective | Better coverage than random |
| `opt_random` | Single-objective | Baselines, high-dimensional spaces |
| `opt_grid` | Single-objective | Small search spaces, reproducibility |
| `opt_bruteforce` | Single-objective | Very small discrete spaces |
| `opt_tpe_with_pruning` | Single-objective | Fast -- stops bad trials early |
| `opt_nsgaii` | Multi-objective | 2 objectives (e.g. returns + drawdown) |
| `opt_nsgaiii` | Multi-objective | 3+ objectives |

All share the same pattern: build an Optuna `Study`, repeatedly call a dynamically created objective that samples hyperparameters, runs the strategy via `_strategy_run(...)`, and converts `TradeStatistics` into a scalar score via `fn_objective(...)` (e.g. `Returns_MaxDrawdown`, `ProfitFactor_MaxDrawdown`).

`compare_optimizers(...)` provides a quick way to benchmark several optimizers on the same objective.

### `asset.py` -- `AssetTest`

`AssetTest` is the **single-asset orchestrator** that glues together a strategy class, splitters, optimizers and statistics:

| Method | Description |
|--------|-------------|
| `bt_strategy_run(data, **kwargs)` | Instantiates the strategy, runs it, computes stats and equity evolution via `TradeStatistics` |
| `bt_strategy_optimize(data, objective, optimizer, **kwargs)` | Builds `OptimizationModels` around the strategy and delegates to a chosen optimizer, returning best hyperparameters |
| `ft_run(data, mode, objective, optimizer, train_idx, test_idx, **kwargs)` | Single forward-test split: optimizes on `train_idx`, evaluates on `test_idx` in `continuous` (signal roll-up) or `sequential` (trade-based) mode |
| `ft_optimize(data, mode, objective, optimizer, **kwargs)` | Full walk-forward optimization: iterates `WalkForwardSplit`, calls `ft_run` per window, aggregates global `trades`, `stats`, `evolution`, `stats_opt`, and `opt_kwargs` |

Dependency chain: `AssetTest` -> `WalkForwardSplit` + `OptimizationModels` + `TradeStatistics` + your strategy subclass.

### `portfolio.py` -- `PortfolioTest`

`PortfolioTest` extends the same orchestration to **multiple assets**, operating on `Dict[str, DataFrame]` instead of a single `DataFrame`:

| Method | Description |
|--------|-------------|
| `bt_strategy_run(data, **kwargs)` | Loops over each asset, runs the strategy per asset, collects per-asset trades/stats/evolution, then computes aggregated portfolio-level stats via `TradeStatistics` with weights |
| `bt_strategy_optimize(...)` | Identical to the single-asset version, called with one representative asset's data |
| `ft_run(...)` | Like `AssetTest.ft_run`, applied to one asset's data at a time |
| `ft_optimize(data, ...)` | Per-asset walk-forward splits and optimization, then concatenates all results into portfolio-level `pf_trades`, `pf_stats`, `pf_evolution`, `pf_stats_opt`, `pf_opt_kwargs` |

Both `AssetTest` and `PortfolioTest` rely on a **shared contract**: the strategy type must implement `run()` (like `StrategyBase`/`StrategyVectBase`), and `TradeStatistics` must be able to interpret the resulting trades and underlying OHLCV data to compute KPIs consistently across single-asset and portfolio tests.
