# AGENT.md

## Project Overview
- **What it does**: A comprehensive back-testing and forward-testing framework for algorithmic trading strategies across crypto, stocks, and forex`
- **Key dependencies**: pandas, numpy

---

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

---

## Code Style

### Naming Conventions
- **Variables**: snake_case (`entry_price`, `in_market`)
- **Constants**: UPPER_SNAKE_CASE (`MAX_RETRIES`)
- **Classes**: PascalCase (`StrategyVectBase`, `AssetsLoader`)
- **Methods/Functions**: snake_case (`get_signals`, `on_start`)
- **Private methods**: single underscore prefix (`_get_trades`, `_calculate_exits`)
- **DataFrame columns**: PascalCase (`EntryTime`, `ExitPrice`, `Close`, `ReturnPct`)
- **Strategy signal attributes**: snake_case (`long_entry`, `short_exit`)
- **kwargs keys**: snake_case (`period_fast`, `market_side`)

### Formatting
- **Indentation**: 4 spaces
- **Max line length**: [e.g. 100 / 120 characters — pick one]
- **Blank lines**: 1 between methods inside a class, 2 between top-level definitions
- **Import ordering**: stdlib → third-party (pandas, numpy) → local (backtester.*), separated by blank lines
- **Trailing commas**: no
- **Quotes**: [single / double — you use single in most places, confirm?]

---

## Type Hints
- **Function signatures**: Always annotate arguments and return types
- **Syntax**: Use `Union[X, Y]` and `Optional[X]` (not `X | Y`) — keeps 3.8 compatibility per your prerequisites
- **Return types**:
  - Single side strategies return `pd.Series`
  - Both-side strategies return `pd.DataFrame`
  - Use `Union[pd.Series, pd.DataFrame]` where the return depends on `market_side`
- **numpy arrays**: Annotate as `np.ndarray`
- **Variables**: Only annotate when not obvious from assignment
- **Common patterns in this project**:
```python
def get_signals(self, long_entry: pd.Series, ...) -> Union[pd.Series, pd.DataFrame]:
def _get_trades(self, signals: Union[pd.DataFrame, pd.Series]) -> pd.DataFrame:
def _trades(self, df: pd.DataFrame, ..., commission: float) -> pd.DataFrame:
```

---

## Docstrings
- **Style**: NumPy
- **Where**: All public classes and methods. Skip private methods unless the logic is non-obvious
- **Sections to include**: Args, Returns. Include Raises only when the method validates and raises explicitly
- **Examples section**: [yes / no]

NumPy style example:
```python
def get_limit_signals(self, df_signals: pd.DataFrame, ...) -> pd.Series:
    """
    Generate limit order exit signals from entry signals and SL/TP levels.

    Parameters
    ----------
    df_signals : pd.DataFrame
        DataFrame containing entry signals, stop loss, and take profit columns.
    stop_loss_col : str
        Column name for stop loss prices.
    take_profit_col : str
        Column name for take profit prices.

    Returns
    -------
    pd.Series
        Series with 1 for entry, -1 for exit, 0 for hold.
    """
```

---

## Comments
- **Inline comments**: Only when logic is non-obvious. Never restate what the code does
- **Section dividers**: Yes, use `# --- Section Name ---` to separate logical blocks within a method (e.g. `# --- 1. Asset returns ---`, `# --- 2. Build in-market mask ---`)
- **TODO format**: `# TODO: description`

---

## Error Handling
- **Validation**: Validate inputs at the top of public methods (e.g. `market_side` check in `__init__`)
- **Style**: Raise early, fail loud
- **Custom exceptions**: [yes / no — do you have any defined already?]
- **Empty data**: Return empty `pd.DataFrame()` early when no valid signals or trades exist

---

## Signal & Trade Conventions
- **Signal values**: `1` = long entry / short exit, `-1` = long exit / short entry, `0` = no action
- **Single-side output**: `pd.Series` named `'signals'`
- **Both-side output**: `pd.DataFrame` with columns `'long'` and `'short'`
- **Trades DataFrame columns**: `EntryTime`, `ExitTime`, `EntryPrice`, `ExitPrice`, `ReturnPct`, `EquityCurve`
- **Equity curve**: Bar-by-bar on `self.data`, per-trade on `trades` DataFrame
- **Drawdown**: Computed on wealth (`EquityCurve + 1`), always `<= 0`
- **Commission**: Applied as a subtraction on both entry and exit bars in bar-by-bar returns

---

## Performance Guidelines
- Prefer vectorized pandas/numpy over loops
- Loops are acceptable only when state must be tracked bar-by-bar (e.g. limit order position tracking)
- Avoid `.iterrows()`, `.apply()` on large DataFrames, and repeated `.loc` inside loops
- Use `searchsorted` for mapping timestamps to positional indices
- Use numpy boolean arrays for masks (`np.zeros(..., dtype=bool)`) instead of pandas Series where possible inside hot paths
- Use `int8` dtype for signal arrays

---

## Testing
- **Framework**: [pytest / unittest — pick one]
- **Test file location**: [e.g. `tests/`]
- **Naming**: `test_<module>.py`, test functions as `test_<what_it_does>`
- **Priority areas to test**:
  - Signal generation logic (entry/exit correctness)
  - Limit order SL/TP detection
  - Return and drawdown calculations
  - Edge cases: empty data, single trade, overlapping signals, end-of-data forced exit