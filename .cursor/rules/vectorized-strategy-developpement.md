# Vectorized Strategy Development

This document focuses only on building and developing **vectorized** trading strategies: all entry/exit conditions are pre-computed over the full history, and the backtest aligns entry signals to exit signals to obtain trades and return percentages. No bar-by-bar loop is used.

**Source:** [src/lab/strategy/blueprint.py](src/lab/strategy/blueprint.py)

---

## 1. StrategyVectBase module

`StrategyVectBase` is the base class for every strategy tested in a vectorized way. It lives in [src/lab/strategy/blueprint.py](src/lab/strategy/blueprint.py) (lines 257–455).

### Role

- All entry/exit conditions are pre-computed as **boolean** `pd.Series` over the full OHLCV history.
- The backtest **aligns entry bars to exit bars** to form trades and compute return percentages.
- **Signals** (bar-by-bar 1 / -1 / 0, or long/short columns) are derived from those booleans and are used for **forward testing** to simulate realistic execution; they are **not** required for the backtest trade/return computation itself.

### Constructor — `__init__(data, market_side, commission)`

- **data:** `pd.DataFrame` — OHLCV DataFrame (index = time).
- **market_side:** `str` — `'long'`, `'short'`, or `'both'`.
- **commission:** `float` — Commission per trade (default 0.0).

The constructor stores `self.data`, `self.market_side`, `self.commission`, and `self._index = data.index`. No trade logic runs here.

### `_get_signals(long_entry, long_exit, short_entry, short_exit)`

Builds the bar-by-bar signal Series or DataFrame from the four boolean Series:

- **Long side:** `np.select([long_entry, long_exit], [1, -1], default=0)` → 1 = long entry, -1 = long exit, 0 = hold.
- **Short side:** `np.select([short_entry, short_exit], [-1, 1], default=0)` → -1 = short entry, 1 = short exit, 0 = hold.
- **Single side:** Returns a single `pd.Series` named `'long'` or `'short'`.
- **Both sides:** Returns a `pd.DataFrame` with columns `'long'` and `'short'`. For both, long exit also considers short entry (flatten position before flipping), and short exit considers long entry.

These signals are used for **forward testing**; the backtest uses the same booleans indirectly via `_get_trades(signals)`.

### `_get_trades(signals)`

Converts the signal Series or DataFrame into a **trades** DataFrame:

- **Series:** Finds bars where the signal is non-zero, takes diff to get transition bars, pairs entry bars with exit bars, then calls `_trades()`. Returns columns including `EntryTime`, `EntryPrice`, `ExitTime`, `ExitPrice`, `ReturnPct`, `EquityCurve`.
- **DataFrame (both):** Runs the same process per side (`'long'`, `'short'`), scales each side’s `ReturnPct` by 1/2, then merges by `ExitTime` (e.g. `groupby('ExitTime').agg(...)`) and builds a single `EquityCurve`.

Empty or no valid transitions yield an empty DataFrame.

### `_trades(df, df_trades, market_side, commission, exit_last_entry)`

Core alignment and return computation:

1. **Trim:** Drops a leading bar if it is exit-only; if the last bar is entry-only, either appends a synthetic exit at last bar (when `exit_last_entry=True`) or drops that last entry.
2. **Pair:** Splits `df_trades` into entry rows (signal 1 for long, -1 for short) and exit rows; builds one row per trade with `EntryTime`, `EntryPrice`, `ExitTime`, `ExitPrice` from index and `Close`.
3. **Commission and ReturnPct:**
   - Long: `entry_price_commissioned = EntryPrice * (1 + commission)`, `exit_price_commissioned = ExitPrice * (1 - commission)`, then `ReturnPct = (exit_price_commissioned - entry_price_commissioned) / entry_price_commissioned`.
   - Short: same with signs adjusted so that profit is when price falls.

Returns a DataFrame with one row per trade.

### `run()`

1. Calls `self.on_start()` — the strategy **must** set `self.long_entry`, `self.long_exit`, `self.short_entry`, `self.short_exit` here.
2. Calls `_get_signals(...)` with those four attributes.
3. Calls `_get_trades(signals)`.
4. Returns `(trades, signals)`.

**Summary:** In the vectorized model, **backtesting** only needs the four boolean Series (set in `on_start()`) to build trades and return %. **Signals** are the bar-by-bar 1/-1/0 (or long/short columns) used for forward/testing execution simulation.

---

## 2. Strategy contract

Every vectorized strategy must follow this contract.

### Inheritance and initialization

- Inherit **StrategyVectBase** from `lab.strategy.blueprint`.
- Accept `(data, market_side, commission, **kwargs)` in `__init__`.

### Constraints

- **Maximum 3 technical indicators** per strategy.
- **Maximum 5 parameters** (kwargs) used to compute those indicators.

### Required attributes (set in `on_start()`)

All must be `pd.Series` with **boolean** dtype, index-aligned to `data`:

| Attribute       | Type            | Description        |
|----------------|-----------------|--------------------|
| `self.long_entry`  | `pd.Series[bool]` | Bars where long is opened  |
| `self.long_exit`   | `pd.Series[bool]` | Bars where long is closed  |
| `self.short_entry` | `pd.Series[bool]` | Bars where short is opened |
| `self.short_exit`  | `pd.Series[bool]` | Bars where short is closed |

### Registering the strategy for optimization and testing

After you create a new vectorized strategy, **you must also add it to** [`src/lab/strategy/strategies.py`](src/lab/strategy/strategies.py) **(lines 882–921)** to make it discoverable by the research/optimization machinery.

> **IMPORTANT:**  
> When you register your new strategy in `strategies.py`, you will also need to add the parameter definitions, which include a `(low, high, step)` triple for each optimizable parameter.  
> **Make sure that `(high - low)` is divisible by `step`** for _every parameter_. If not, the parameter sweep/search in `strategies.py` will not work properly and may raise an error or skip the strategy.

---

### Example: SMA 50/200 crossover

Moving average crossover with two simple moving averages (lengths 50 and 200). Only two indicators (two SMAs), two parameters (`period_fast`, `period_slow`).

```python
import pandas as pd

from lab.strategy.blueprint import StrategyVectBase
from lab.technical.moving_average import MovingAverage


class SMACrossover(StrategyVectBase):
    """
    Simple moving average crossover: long when fast crosses above slow,
    short when fast crosses below slow. Exit on the opposite crossover.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'both',
        commission: float = 0.0,
        **kwargs
    ) -> None:
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_fast = self.kwargs.get('period_fast', 50)
        period_slow = self.kwargs.get('period_slow', 200)

        ma = MovingAverage(self.data)
        sma_fast = ma.SMA(period=period_fast)
        sma_slow = ma.SMA(period=period_slow)

        # Crossovers: current above/below and previous below/above
        bull_cross = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
        bear_cross = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

        self.long_entry  = bull_cross
        self.long_exit   = bear_cross
        self.short_entry = bear_cross
        self.short_exit  = bull_cross
```

Usage: instantiate with OHLCV `data`, then `trades, signals = strategy.run()`.

---

## 3. Types of trading strategies

Understanding strategy types helps choose indicators and logic.

### Trend strategies

Identify the overall direction of the market. Traders look for long-term to medium-term trends and try to maximize profits by holding positions in the direction of the prevailing trend (e.g. a “buy and hold” approach following the trend). Typical tools: moving averages, ADX, trend-following indicators.

### Breakout strategies

Enter when price moves above a defined resistance level or below a support level, signaling the start of a potential new trend. The goal is to capture significant short-term to medium-term price movements, often during higher volatility, by capitalizing on the transition from consolidation to breakout. Typical tools: channels (e.g. Donchian), volatility (ATR), volume.

### Momentum strategies

Fast-paced, short-term approach: buy assets that are rapidly increasing in price and sell before they peak. Driven by market sentiment; traders follow momentum rather than fundamentals and use technical indicators to identify acceleration in price and volume. They require strict risk management (e.g. trailing stop-losses) to handle high volatility and rapid reversals. Typical tools: RSI, ROC, TRIX, momentum oscillators.

### Chart pattern trading

Uses specific visual patterns on candlestick charts (e.g. head and shoulders, double tops/bottoms, triangles) to predict trend reversals or continuations. Implemented in this lab via the CandlePatterns module and, where relevant, swing points.

---

## 4. Tools and indicators available

All indicators live under [src/lab/technical/](src/lab/technical). Below is a concise reference; refer to each module's source for full method lists and column names.

### MovingAverage — [moving_average.py](src/lab/technical/moving_average.py)

- **Instantiation:** `ma = MovingAverage(data)` with OHLCV DataFrame.
- **Return type:** All methods return `pd.Series` (never DataFrame).
- **Default:** Methods operate on `'Close'` unless you pass a Series (e.g. `ma.SMA(series, period=20)`).

| MA     | Full Name                   | Extra params              |
|--------|-----------------------------|---------------------------|
| SMA    | Simple Moving Average       | —                         |
| EMA    | Exponential Moving Average  | —                         |
| WMA    | Weighted Moving Average     | —                         |
| HMA    | Hull Moving Average         | —                         |
| DEMA   | Double Exponential MA       | —                         |
| TEMA   | Triple Exponential MA       | —                         |
| TRIMA  | Triangular MA               | —                         |
| ZLEMA  | Zero-Lag Exponential MA    | —                         |
| RMA    | Regularized MA              | —                         |
| FRAMA  | Fractal Adaptive MA         | —                         |
| SINWMA | Sine Weighted MA            | —                         |
| SWMA   | Symmetric Weighted MA       | —                         |
| SSF    | Ehler's Super Smoother      | —                         |
| ALMA   | Arnaud Legoux MA            | sigma (int), offset (float) |
| KAMA   | Kaufman Adaptive MA        | fast (int), slow (int)    |
| VAMA   | Volume Adjusted MA          | — (needs Volume)          |
| VWMA   | Volume Weighted MA          | — (needs Volume)          |
| NWMA   | Nadaraya-Watson MA          | bandwidth (int)           |

When using TechnicalAnalysis and it accepts `ma_type`, use one of: `'SMA', 'EMA', 'WMA', 'HMA', 'DEMA', 'TEMA', 'TRIMA', 'ZLEMA', 'RMA', 'FRAMA', 'SINWMA', 'SWMA', 'SSF', 'ALMA', 'KAMA', 'VAMA', 'VWMA', 'NWMA'`.

### TechnicalAnalysis — [technical_analysis.py](src/lab/technical/technical_analysis.py)

- **Instantiation:** `ta = TechnicalAnalysis(data)` with OHLCV DataFrame.
- **Column naming:** Column names are f-strings with parameter values. Always use the **same variable names** you passed when indexing (e.g. `period_bb = 20` then `bb[f'BBAND_upper_{period_bb}_{scalar_bb}']`).

**Methods returning Series:** RSI, ADX, ATR, CCI, CMO, ROC, TRIX, SLOPE, DPO, AO, TSI, STC, SMI, ER, INERTIA, CG, CFO, RVI, VHF, UO, RVGI, PGO, ERI, CHOP, MASSI, VBM, COPC, QSTICK, ADOSC, CMF, EFI, EOM, MFI, OBVOSC, PVOLOSC, PVTOSC, KVO, BIAS, RETURN, CUMRETURN, and others. Some return integers (e.g. TTMT, RUN, PVR, CONSECUTIVE); some return ratios (e.g. VWAP, WCP, ERI) — compare to 1.0, not to price. Check each method's docstring in `technical_analysis.py` for scales and exact `.name` patterns.

**Methods returning DataFrame:** BBAND, MACD, STOCH, STOCHRSI, WILLR, KCHANNEL, ACCBAND, DCHANNEL, ABER, UI, KDJ, BRAR, DMI, AARON, CSKP, BPBP, BASP, PSL, VOLOSC, THERMO, SQUEEZE, ICHIMOKU, TDSEQ, FIB, NW_ENVELOPE. Column names follow the pattern with embedded parameters (e.g. `f'MACD_{period_fast}_{period_slow}_{period_signal}'`). VORTEX returns a Series despite the docstring. Special cases: THERMO returns 0/1 flags; SQUEEZE has a momentum column and a SQUEEZE_ON 0/1 column. See `technical_analysis.py` for full column lists.

### SwingPoints — [swing_points.py](src/lab/technical/swing_points.py)

- **Instantiation:** `sp = SwingPoints(df=data)` with OHLCV DataFrame.
- **Return type:** All methods return `pd.Series` of int: `1` = top/peak, `-1` = bottom/trough, `0` = no swing.

**Methods:**

- `swing_prominence(period)` — peak/trough detection with ATR-scaled prominence.
- `swing_retracement(period, pct, lookahead_bias)` — bars where price retraces `pct`% from a rolling high/low. Use **`lookahead_bias=False`** for backtesting.
- `swing_window(n_past, n_future, lookahead_bias)` — points higher/lower than surrounding bars. Use **`lookahead_bias=False`** for backtesting.

**Mapping to entries/exits:** Long entry → swing == -1 (bottom); long exit → swing == 1 (top). Short entry → swing == 1; short exit → swing == -1.

### CandlePatterns — [candlestick_patterns.py](src/lab/technical/candlestick_patterns.py)

- **Instantiation:** `cdl = CandlePatterns(df=data)` with OHLCV DataFrame.
- **Critical:** Pattern methods return **strings** (e.g. `'engulfing_bull'`, `'engulfing_bear'`), not numbers. Compare with `== 'engulfing_bull'`, never `== 1`.

**Pattern methods (examples):** CDL_DOJI, CDL_HAMMER, CDL_MARUBOZU, CDL_ENGULFING, CDL_STAR, CDL_INSIDE, CDL_OUTSIDE, CDL_PIERCING, CDL_3ENGULFING, CDL_3PIERCING, CDL_CONS, CDL_LINESTR, CDL_HIKKAKE, and others. Each method returns a string (e.g. `'engulfing_bull'`, `'engulfing_bear'`); use the exact string returned for comparisons. CDL_STAR uses `'morning_star'` for bullish reversal and `'evening_star'` for bearish reversal (naming relative to preceding candles). See `candlestick_patterns.py` for all method names and return values.

**Exceptions:**

- **CDL_FVG()** returns a DataFrame with numeric columns (`fvg_upper`, `fvg_lower`, `fvg_side`, `fvg_breakaway`); compare `fvg['fvg_side'] == 1` etc.
- **CDL_ORDINAL** and **CDL_ORDINAL_AMPLITUDE** return categorical/ordinal features for pattern mining or ML, not direct entry/exit signals.

