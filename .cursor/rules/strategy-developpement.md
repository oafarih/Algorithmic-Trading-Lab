# Trading Lab — Algorithmic Trading Strategy Development

## Project layout
- Source code : src/lab/
- Strategies  : src/lab/strategy/strategies.py
- Entry point : src/lab/strategy/blueprint.py
- Indicators  : src/lab/technical/technical_analysis.py
- MAs         : src/lab/technical/moving_average.py
- Swings      : src/lab/technical/swing_points.py
- Candles     : src/lab/technical/candlestick_patterns.py
- Backtest    : src/lab/engine/asset.py
- Statistics  : src/lab/engine/statistics.py

## Strategy contract
Every strategy must:
1. Inherit StrategyVectBase from lab.strategy.blueprint
2. Accept (data, market_side, commission, **kwargs) in __init__
3. Store self._close = data['Close'] before calling super().__init__
4. Implement on_start(self) which sets:
   - self.long_entry  : pd.Series[bool]
   - self.long_exit   : pd.Series[bool]
   - self.short_entry : pd.Series[bool]
   - self.short_exit  : pd.Series[bool]

## Strategy design preferences
- Maximum 3 indicators per strategy
- Maximum 5 kwargs (parameters) per strategy
- EMACrossoverADX is the reference template for strategy complexity
- Prefer a trend filter (EMA direction, ADX gate) combined with one entry signal
- Always include a drawdown-limiting mechanism (ADX gate, ATR trailing stop, momentum sign flip, or similar)
- Entry signals should be selective — combine at least 2 conditions to avoid whipsaw
- Exit signals should be fast — exit on first sign of trend weakness rather than waiting for a full reversal

---

## MovingAverage module — src/lab/technical/moving_average.py

### Instantiation
    ma = MovingAverage(data)   # data is OHLCV DataFrame

### Calling convention
    # Default — operates on Close column:
    ema = ma.EMA(period=200)

    # Explicit Series input:
    ema = ma.EMA(self._close, period=200)
    ema = ma.EMA(some_other_series, period=10)

### Return type
ALL MovingAverage methods return pd.Series. Never a DataFrame.

### Available MA types (18 total)
| MA      | Full Name                          | Extra Params                  |
|---------|------------------------------------|-------------------------------|
| SMA     | Simple Moving Average              | —                             |
| EMA     | Exponential Moving Average         | —                             |
| WMA     | Weighted Moving Average            | —                             |
| HMA     | Hull Moving Average                | —                             |
| DEMA    | Double Exponential MA              | —                             |
| TEMA    | Triple Exponential MA              | —                             |
| TRIMA   | Triangular Moving Average          | —                             |
| ZLEMA   | Zero-Lag Exponential MA            | —                             |
| RMA     | Regularized Moving Average         | —                             |
| FRAMA   | Fractal Adaptive MA                | —                             |
| SINWMA  | Sine Weighted MA                   | —                             |
| SWMA    | Symmetric Weighted MA              | —                             |
| SSF     | Ehler's Super Smoother Filter      | —                             |
| ALMA    | Arnaud Legoux MA                   | sigma (int), offset (float)   |
| KAMA    | Kaufman Adaptive MA                | fast (int), slow (int)        |
| VAMA    | Volume Adjusted MA                 | — (needs Volume column)       |
| VWMA    | Volume Weighted MA                 | — (needs Volume column)       |
| NWMA    | Nadaraya-Watson MA                 | bandwidth (int)               |

### Valid ma_type strings for TechnicalAnalysis
When a TechnicalAnalysis method accepts `ma_type`, use one of these exact strings:
'SMA', 'EMA', 'WMA', 'HMA', 'DEMA', 'TEMA', 'TRIMA', 'ZLEMA', 'RMA',
'FRAMA', 'SINWMA', 'SWMA', 'SSF', 'ALMA', 'KAMA', 'VAMA', 'VWMA', 'NWMA'

### VAMA / VWMA require Volume
These two MAs read self.df['Volume'] internally. They will fail on data without a Volume column.
When TechnicalAnalysis uses _get_ma with ma_type='VAMA' or 'VWMA', it still works because
TechnicalAnalysis.ma is a MovingAverage(df) initialized with the full OHLCV DataFrame.

---

## TechnicalAnalysis module — src/lab/technical/technical_analysis.py

### Instantiation
    ta = TechnicalAnalysis(data)   # data is OHLCV DataFrame

### Column naming rule (CRITICAL)
Column names are f-strings that embed the exact parameter variable values.
ALWAYS use the same variable names you passed to the function when indexing columns.

    # Correct:
    period_bb = 20; scalar_bb = 2.0
    bb = ta.BBAND(period=period_bb, scalar=scalar_bb)
    upper = bb[f'BBAND_upper_{period_bb}_{scalar_bb}']

    # WRONG — hardcoded values that might not match:
    upper = bb['BBAND_upper_20_2.0']   # breaks if params change

### Methods returning pd.Series — use directly, no column indexing

| Method | Signature | Series .name | Scale / Range | Notes |
|--------|-----------|-------------|---------------|-------|
| RSI | (period, ma_type) | RSI_{period} | 0–100 | Oscillator |
| RSILAGUERRE | (period, gamma, ma_type) | RSILAGUERRE_{period} | 0–1 | Oscillator (NOT 0-100) |
| ADX | (period, ma_type) | ADX_{period} | 0–100 | Trend strength |
| ATR | (period, normalize, ma_type) | ATR_{period} | Absolute price range | normalize=True → ratio |
| TR | () | TR | Absolute price range | No period param |
| CCI | (period, ma_type) | CCI_{period} | Unbounded, centered 0 | Oversold < -100, overbought > +100 |
| CMO | (period, ma_type) | CMO_{period} | -100 to +100 | Momentum oscillator |
| ROC | (period) | ROC_{period} | Unbounded % | Rate of change |
| TRIX | (period, ma_type) | TRIX_{period} | Unbounded (small decimals) | Triple-smoothed pct_change |
| SLOPE | (period, normalize) | SLOPE_{period} | Unbounded | Linear regression slope |
| DPO | (period, ma_type) | DPO_{period} | Ratio centered ~0 | Detrended price |
| AO | (period_fast, period_slow, ma_type) | AO_{period_fast}_{period_slow} | Ratio centered ~0 | Awesome oscillator |
| TSI | (period_fast, period_slow, ma_type) | TSI_{period_fast}_{period_slow} | -100 to +100 | True strength |
| STC | (period_fast, period_slow, period_signal, period_k, period_d, ma_type) | STC_{pf}_{ps}_{psig}_{pk}_{pd} | 0–100 | Schaff trend cycle |
| SMI | (period, period_fast, period_slow, ma_type) | SMI_{period}_{period_fast}_{period_slow} | Unbounded | SMI ergodic |
| ER | (period) | ER_{period} | -1 to +1 | Efficiency ratio |
| INERTIA | (period, ma_type) | INERTIA_{period} | Unbounded | Slope of RVI |
| CG | (period) | CG_{period} | Ratio | Center of gravity |
| CFO | (period) | CFO_{period} | Ratio centered ~0 | Chande forecast |
| RVI | (period, ma_type) | RVI_{period} | 0–100 | Relative volatility |
| VHF | (period) | VHF_{period} | 0+ | Vertical horizontal filter |
| UO | (period) | UO_{period} | 0–100 | Ultimate oscillator |
| RVGI | (period, ma_type) | RVGI_{period} | Ratio centered ~0 | Relative vigor |
| PGO | (period, ma_type) | PGO_{period} | Unbounded | Pretty good oscillator |
| ERI | (period, ma_type) | ERI_{period} | Ratio ~1.0 | Elder ray |
| CHOP | (period, ma_type) | CHOP_{period} | 0–100 | Choppiness (high = choppy) |
| MASSI | (period_fast, period_slow, ma_type) | MASSI_{period_fast}_{period_slow} | ~20–30 | Mass index |
| VBM | (period, ma_type) | VBM_{period} | Unbounded | Volatility-based momentum |
| COPC | (period, period_fast, period_slow) | COPC_{period}_{period_fast}_{period_slow} | Unbounded | Coppock curve |
| QSTICK | (period_fast, period_slow, ma_type) | QSTICK_{period_fast}_{period_slow} | Ratio centered ~0 | |
| ADOSC | (period_fast, period_slow, ma_type) | ADOSC_{period_fast}_{period_slow} | Unbounded | Accum/dist oscillator |
| CMF | (period) | CMF_{period} | -1 to +1 | Chaikin money flow |
| EFI | (period, ma_type) | EFI_{period} | Unbounded | Elder's force |
| EOM | (period, ma_type) | EOM_{period} | Unbounded | Ease of movement |
| MFI | (period) | MFI_{period} | 0–100 | Money flow index |
| OBVOSC | (period_fast, period_slow, ma_type) | OBVOSC_{period_fast}_{period_slow} | Unbounded | OBV oscillator |
| PVOLOSC | (period_fast, period_slow, ma_type) | PVOLOSC_{period_fast}_{period_slow} | Unbounded | Price-volume osc |
| PVTOSC | (period_fast, period_slow, ma_type) | PVTOSC_{period_fast}_{period_slow} | Unbounded | Price-volume trend osc |
| KVO | (period_fast, period_slow, ma_type) | KVO_{period_fast}_{period_slow} | Unbounded | Klinger volume osc |
| BIAS | (period, ma_type) | BIAS_{period} | Ratio centered ~0 | Price vs MA deviation |
| RETURN | (period, log) | RETURN_{period} or RETURN_LOG_{period} | Unbounded % | Period return |
| CUMRETURN | (period, log) | CUMRETURN_{period} or CUMRETURN_LOG_{period} | Unbounded % | Cumulative return |

#### Special integer-returning Series (CRITICAL — do NOT treat as float oscillators)

| Method | Signature | Series .name | Values | Meaning |
|--------|-----------|-------------|--------|---------|
| TTMT | (period) | TTMT_{period} | 1 or -1 | 1 = bullish, -1 = bearish (never 0) |
| RUN | (period, period_fast, period_slow, ma_type) | RUN_{period}_{period_fast}_{period_slow} | 1, 0, -1 | 1 = long run, -1 = short run, 0 = neutral |
| PVR | () | PVR | -2, -1, 1, 2 | Price-volume rank (no period param) |
| CONSECUTIVE | () | CONSECUTIVE | Signed int | Positive = consecutive down candles, negative = consecutive up candles (uses Open-Close sign) |
| BOP | () | BOP | Float ~-100 to +100 | Balance of power (no period param) |

#### Special ratio-returning Series (CRITICAL — do NOT compare against absolute price)

| Method | Signature | Series .name | Scale | Usage |
|--------|-----------|-------------|-------|-------|
| VWAP | (period) | VWAP_{period} | Ratio ~1.0 | VWAP/Close. Values > 1 mean close is below VWAP (cheap). Compare against 1.0, NOT against close price |
| WCP | () | WCP | Ratio ~1.0 | Weighted close / close. Compare against 1.0, NOT against close price |
| ERI | (period, ma_type) | ERI_{period} | Ratio ~1.0 | (High/MA + Low/MA) / 2 |

#### No-period methods
These take NO period parameter: BOP(), TR(), PDIST(), WCP(), CONSECUTIVE(), PVR()

### Methods returning pd.DataFrame — MUST index by column name

    BBAND(period, scalar, normalize=False, ma_type='SMA')
      col[0] → f'BBAND_upper_{period}_{scalar}'
      col[1] → f'BBAND_lower_{period}_{scalar}'
      col[2] → f'BBAND_middle_{period}_{scalar}'
      col[3] → f'BBAND_range_{period}_{scalar}'
      NOTE: 4 columns, not 3. The middle band exists and is commonly needed for exits.

    MACD(period_fast, period_slow, period_signal, ma_type='SMA')
      col[0] → f'MACD_{period_fast}_{period_slow}_{period_signal}'
      col[1] → f'MACD_signal_{period_fast}_{period_slow}_{period_signal}'
      col[2] → f'MACD_hist_{period_fast}_{period_slow}_{period_signal}'

    STOCH(period, period_signal, ma_type='SMA')
      col[0] → f'STOCH_{period}_{period_signal}'
      col[1] → f'STOCH_ma_{period}_{period_signal}'
      col[2] → f'STOCH_diff_{period}_{period_signal}'

    STOCHRSI(period, period_signal, ma_type='SMA')
      col[0] → f'STOCHRSI_{period}_{period_signal}'
      col[1] → f'STOCHRSI_ma_{period}_{period_signal}'
      col[2] → f'STOCHRSI_diff_{period}_{period_signal}'

    WILLR(period)
      col[0] → f'WILLR_high_{period}'
      col[1] → f'WILLR_low_{period}'
      col[2] → f'WILLR_osc_{period}'

    KCHANNEL(period, scalar, normalize=False, ma_type='SMA')
      col[0] → f'KCHANNEL_upper_{period}_{scalar}'
      col[1] → f'KCHANNEL_lower_{period}_{scalar}'
      col[2] → f'KCHANNEL_range_{period}_{scalar}'

    ACCBAND(period, scalar, normalize=False, ma_type='SMA')
      col[0] → f'ACCBAND_upper_{period}_{scalar}'
      col[1] → f'ACCBAND_lower_{period}_{scalar}'
      col[2] → f'ACCBAND_range_{period}_{scalar}'

    DCHANNEL(period, normalize=False)
      col[0] → f'DCHANNEL_upper_{period}'
      col[1] → f'DCHANNEL_lower_{period}'
      col[2] → f'DCHANNEL_range_{period}'

    ABER(period, normalize=False, ma_type='SMA')
      col[0] → f'ABER_zg_{period}'     (center line)
      col[1] → f'ABER_sg_{period}'     (upper = center + ATR)
      col[2] → f'ABER_xg_{period}'     (lower = center - ATR)

    UI(period)
      col[0] → f'UI_down_{period}'
      col[1] → f'UI_up_{period}'
      col[2] → f'UI_osc_{period}'

    KDJ(period, ma_type='SMA')
      col[0] → f'KDJ_k_{period}'
      col[1] → f'KDJ_d_{period}'
      col[2] → f'KDJ_j_{period}'

    BRAR(period)
      col[0] → f'BRAR_ar_{period}'
      col[1] → f'BRAR_br_{period}'

    DMI(period, ma_type='SMA')
      col[0] → f'DMI_plus_{period}'
      col[1] → f'DMI_minus_{period}'
      col[2] → f'DMI_osc_{period}'

    AARON(period)
      col[0] → f'AARON_up_{period}'
      col[1] → f'AARON_down_{period}'
      col[2] → f'AARON_osc_{period}'

    CSKP(period_fast, period_slow, normalize=False, ma_type='SMA')
      col[0] → f'CSKP_long_{period_fast}_{period_slow}'
      col[1] → f'CSKP_short_{period_fast}_{period_slow}'
      col[2] → f'CSKP_diff_{period_fast}_{period_slow}'

    BPBP(period, ma_type='SMA')
      col[0] → f'BPBP_bull_{period}'
      col[1] → f'BPBP_bear_{period}'

    BASP(period, ma_type='SMA')
      col[0] → f'BASP_buy_{period}'
      col[1] → f'BASP_sell_{period}'
      col[2] → f'BASP_osc_{period}'

    PSL(period)
      col[0] → f'PSL_bull_{period}'
      col[1] → f'PSL_bear_{period}'
      col[2] → f'PSL_osc_{period}'

    VOLOSC(period, period_fast, period_slow, ma_type='SMA')
      col[0] → f'VOLOSC_pos_{period}_{period_fast}_{period_slow}'
      col[1] → f'VOLOSC_neg_{period}_{period_fast}_{period_slow}'

    THERMO(period, long, short, ma_type='SMA')
      col[0] → f'THERMO_long_{period}_{long}_{short}'
      col[1] → f'THERMO_short_{period}_{long}_{short}'
      CRITICAL: Values are int 0 or 1 (boolean flags), NOT float oscillator values.
      THERMO_long = 1 means low volatility (thermometer < long * MA).
      THERMO_short = 1 means high volatility (thermometer > short * MA).

    SQUEEZE(period_bb, period_kc, period_mom, scalar_bb, scalar_kc, ma_type='SMA')
      col[0] → f'SQUEEZE_{period_bb}_{period_kc}_{period_mom}_{scalar_bb}_{scalar_kc}'
        Float: momentum value (positive = bullish, negative = bearish)
      col[1] → f'SQUEEZE_ON_{period_bb}_{period_kc}_{period_mom}_{scalar_bb}_{scalar_kc}'
        Int 0 or 1: 1 = bands are squeezed (BB inside KC), 0 = no squeeze

    ICHIMOKU(period_tenkan, period_kijun, period_senkou, period_chikou, normalize=False)
      Key pattern: _ichi = f'{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}'
      col[0] → f'ICHIMOKU_tenkan_{_ichi}'
      col[1] → f'ICHIMOKU_kijun_{_ichi}'
      col[2] → f'ICHIMOKU_senkou_a_{_ichi}'    (shifted forward by period_kijun)
      col[3] → f'ICHIMOKU_senkou_b_{_ichi}'    (shifted forward by period_kijun)
      col[4] → f'ICHIMOKU_chikou_{_ichi}'      (shifted back by period_chikou)
      All values are absolute price levels (unless normalize=True).
      When normalize=True, 2 extra columns are added: ICHIMOKU_ten_kij_ and ICHIMOKU_senk_a_b_

    TDSEQ()
      col[0] → 'TDSEQ_up'      (int: 0 or positive count 1–10)
      col[1] → 'TDSEQ_down'    (int: 0 or positive count 1–10)
      col[2] → 'TDSEQ_osc'     (int: up - down)
      No period parameter. Column names have NO period suffix.

    FIB(period, normalize=False)
      15 columns for Fibonacci levels:
      f'FIB_{period}_{level}' for level in [0.0, 0.1, 0.2, 0.236, 0.3, 0.382, 0.4, 0.5,
                                              0.6, 0.618, 0.7, 0.786, 0.8, 0.9, 1.0]
      Values are absolute price levels (unless normalize=True → ratio deviations from close).

    NW_ENVELOPE(period, bandwidth, pct)
      col[0] → f'NW_MA_{period}_{bandwidth}_{pct}'
      col[1] → f'NW_UPPER_{period}_{bandwidth}_{pct}'
      col[2] → f'NW_LOWER_{period}_{bandwidth}_{pct}'

    VORTEX(period)
      DESPITE the docstring saying DataFrame, it actually returns pd.Series.
      Series .name → f'VORTEX_{period}'
      Values are unbounded floats centered ~0 (VI+ minus VI-).
      Positive = bullish, negative = bearish.

    BIAS(period, ma_type='SMA')
      Normally returns pd.Series with .name = f'BIAS_{period}'
      EXCEPTION: when ma_type='ALL', returns a pd.DataFrame with one column per MA type,
      each named f'BIAS_{ma_type}_{period}'.

---

## SwingPoints module — src/lab/technical/swing_points.py

### Instantiation
    sp = SwingPoints(df=data)   # data is OHLCV DataFrame

### Return type
ALL three methods return pd.Series of int with values:
    1  = top / peak identified
   -1  = bottom / trough identified
    0  = no swing point (default)

### For trading signals
    Long entry  → swing == -1   (bottom detected — price bounced from a low)
    Long exit   → swing ==  1   (top detected — price peaked)
    Short entry → swing ==  1   (top detected)
    Short exit  → swing == -1   (bottom detected)

### Methods

    swing_prominence(period)
      .name → f'swing_prominence_{period}'
      Uses scipy.signal.find_peaks with ATR-scaled prominence.
      Requires enough data history for ATR calculation.
      No lookahead bias parameter — detection is causal.

    swing_retracement(period, pct, lookahead_bias)
      .name → f'swing_retracement_{period}_{pct}'
      Labels bars where price retraced pct% from a rolling high (top=1) or low (bottom=-1).
      CRITICAL: Set lookahead_bias=False for backtesting. True uses future data.
      With lookahead_bias=False, the signal appears at the bar where retracement is first detected,
      NOT at the actual peak/trough — this is correct for live trading.

    swing_window(n_past, n_future, lookahead_bias)
      .name → f'swing_window_{n_past}_{n_future}'
      Identifies points higher (top=1) or lower (bottom=-1) than all surrounding bars.
      With lookahead_bias=False, the signal is shifted by n_future bars (delayed detection).
      For backtesting, ALWAYS use lookahead_bias=False.

---

## CandlePatterns module — src/lab/technical/candlestick_patterns.py

### Instantiation
    cdl = CandlePatterns(df=data)   # data is OHLCV DataFrame

### CRITICAL: ALL pattern methods return pd.Series of STRINGS, not numbers

The default value is '' (empty string) meaning no pattern detected.
NEVER compare candlestick outputs with numeric operators (== 1, == -1, > 0).
ALWAYS compare with the exact string value.

    # CORRECT:
    engulf = cdl.CDL_ENGULFING()
    bull_engulf = (engulf == 'engulfing_bull')
    bear_engulf = (engulf == 'engulfing_bear')
    no_pattern  = (engulf == '')

    # WRONG — will always be False:
    bull_engulf = (engulf == 1)
    bear_engulf = (engulf == -1)

### Pattern methods and their exact string values

| Method | Params | Bullish String | Bearish String |
|--------|--------|---------------|----------------|
| CDL_DOJI | (pct=0.05, n=5) | 'doji', 'doji_dragonfly' | 'doji_gravestone' |
| CDL_HAMMER | (pct_rng, n=50) | 'hammer_bull' | 'hammer_bear' |
| CDL_MARUBOZU | (pct=0.8) | 'marubozu_bull', 'marubozu_close_bull' | 'marubozu_bear', 'marubozu_close_bear' |
| CDL_SPINNING | (pct_rng, n=100) | 'spinning' (neutral) | 'spinning' (neutral) |
| CDL_PIN | (pct_rng, n_rng) | 'pin_up' | 'pin_down' |
| CDL_INSIDE | () | 'inside_bull' | 'inside_bear' |
| CDL_OUTSIDE | () | 'outside_bull' | 'outside_bear' |
| CDL_ENGULFING | () | 'engulfing_bull' | 'engulfing_bear' |
| CDL_PIERCING | () | 'piercing_bull' | 'piercing_bear' |
| CDL_3ENGULFING | () | 'three_engulfing_bull' | 'three_engulfing_bear' |
| CDL_3PIERCING | () | 'three_piercing_bull' | 'three_piercing_bear' |
| CDL_STAR | (n=5) | 'evening_star' | 'morning_star' |
| CDL_ADVANCEBLOCK | () | 'advance_block_bull' | 'advance_block_bear' |
| CDL_TASUKIGAP | () | 'tasuki_gap_bull' | 'tasuki_gap_bear' |
| CDL_SANDWICH | () | 'sandwich_bull' | 'sandwich_bear' |
| CDL_CONS | (pct=0.5) | 'white_soldiers' | 'black_crows' |
| CDL_LINESTR | () | 'line_strike_bull' | 'line_strike_bear' |
| CDL_3RISING | () | 'rising_three' (bull only) | — |
| CDL_3FALLING | () | — | 'falling_three' (bear only) |
| CDL_HIKKAKE | () | 'hikkake_bull' | 'hikkake_bear' |

### CDL_STAR naming is INVERTED relative to convention
CDL_STAR returns 'evening_star' when the BULLISH condition triggers and
'morning_star' when the BEARISH condition triggers. This is because the
pattern detection looks at the structure of the star relative to the
surrounding candles, where an evening star follows bullish candles
(signaling reversal down) and a morning star follows bearish candles
(signaling reversal up). Use accordingly:
    Long entry  → cdl.CDL_STAR() == 'morning_star'    (bearish exhaustion → buy)
    Short entry → cdl.CDL_STAR() == 'evening_star'     (bullish exhaustion → sell)

### CDL_DOJI: has 3 possible non-empty values
'doji' is the basic pattern. 'doji_dragonfly' (long lower wick) is bullish.
'doji_gravestone' (long upper wick) is bearish. Use .str.contains() or check each:
    bull_doji = (doji == 'doji_dragonfly')
    bear_doji = (doji == 'doji_gravestone')
    any_doji  = (doji != '')

### CDL_MARUBOZU: has 4 possible non-empty values
'marubozu_bull' and 'marubozu_bear' are standard. 'marubozu_close_bull' and
'marubozu_close_bear' are the stronger variant (no wick on one side).
Use .str.startswith() or .str.contains() to catch both variants:
    bull_marubozu = engulf.str.startswith('marubozu') & engulf.str.contains('bull')

### Exceptions — methods that do NOT return pattern strings

    CDL_FVG()
      Returns pd.DataFrame with 4 numeric columns:
        'fvg_upper'     : float (-1.0 when no FVG)
        'fvg_lower'     : float (-1.0 when no FVG)
        'fvg_side'      : int (1 = bullish, -1 = bearish, 0 = none)
        'fvg_breakaway'  : int (1 = breakaway gap, 0 = normal)
      These CAN be compared numerically: fvg['fvg_side'] == 1

    CDL_ORDINAL(d, drift, min_pct)
      Returns pd.Series of category dtype — comma-separated return-sign strings.
      For pattern mining / ML features, NOT for direct entry/exit signals.

    CDL_ORDINAL_AMPLITUDE(d, max_pct, pct_step, sign)
      Returns pd.Series of category dtype — comma-separated amplitude strings.
      For pattern mining / ML features, NOT for direct entry/exit signals.

---

## Mandatory validation in on_start()
After building entry/exit masks, always assert:
    assert isinstance(self.long_entry, pd.Series), "long_entry must be Series"
    assert self.long_entry.dtype == bool, "long_entry must be boolean Series"
    assert self.long_entry.sum() > 0, "No long entries generated — check indicator columns"

## Backtesting
Use AssetTest:
    from lab.engine.asset import AssetTest
    tester = AssetTest(MyStrategy)
    trades, stats, evolution = tester.bt_strategy_run(data,
        market_side='both', commission=0.001)

## Pass/Fail criteria
A strategy PASSES if ALL of the following hold:
  - Returns                  >= 0
  - Number Of Trades         >= 20
  - Avg Profit Factor        >= 1.5
  - Win Rate                 >= 0.25
  - Max Drawdown             < Max Drawdown BnH
  - Avg Drawdown             < Avg Drawdown BnH
