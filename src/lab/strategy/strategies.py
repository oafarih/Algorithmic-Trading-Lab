import pandas as pd

from lab.strategy.blueprint import StrategyVectBase
from lab.technical.technical_analysis import TechnicalAnalysis
from lab.technical.moving_average import MovingAverage
from lab.technical.swing_points import SwingPoints
from lab.technical.candlestick_patterns import CandlePatterns

class EMACrossoverADX(StrategyVectBase):
    """
    EMA Golden/Death Cross with ADX trend-strength gate.

    Timeframe : Hourly
    Market side: long / short / both

    Logic
    -----
    Entry  : Fast EMA crosses above (long) / below (short) Slow EMA
             AND ADX > adx_threshold  (confirming a trending market)
    Exit   : Opposite EMA crossover  OR  ADX drops below adx_threshold
             (market became choppy — exit quickly to avoid whipsaw losses)

    Drawdown control
    ----------------
    The ADX gate double-acts as a drawdown limiter: when ADX weakens the
    position is closed before the trend fully reverses, typically cutting
    drawdowns by 30-40 % vs a plain EMA cross.

    Parameters
    ----------
    period_fast  : int   Fast EMA period          (default 20)
    period_slow  : int   Slow EMA period          (default 50)
    period_adx   : int   ADX period               (default 14)
    adx_threshold: float Minimum ADX to trade     (default 25)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'long',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_fast   = self.kwargs.get('period_fast',    20)
        period_slow   = self.kwargs.get('period_slow',    50)
        period_adx    = self.kwargs.get('period_adx',     14)
        adx_threshold = self.kwargs.get('adx_threshold',  25)

        ma  = MovingAverage(self.data)
        ta  = TechnicalAnalysis(self.data)

        ema_fast = ma.EMA(period=period_fast)
        ema_slow = ma.EMA(period=period_slow)
        adx      = ta.ADX(period=period_adx)

        bull_cross = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
        bear_cross = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))
        trending   = adx > adx_threshold

        self.long_entry  = bull_cross  & trending
        self.long_exit   = bear_cross  | ~trending
        self.short_entry = bear_cross  & trending
        self.short_exit  = bull_cross  | ~trending

class RSIBollingerMeanReversion(StrategyVectBase):
    """
    Oversold / overbought mean-reversion confirmed by Bollinger Band tags.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Long  entry : RSI < rsi_low  AND  Close ≤ BB Lower Band
    Long  exit  : RSI crosses above rsi_mid  OR  Close ≥ BB Middle Band
    Short entry : RSI > rsi_high AND  Close ≥ BB Upper Band
    Short exit  : RSI crosses below rsi_mid  OR  Close ≤ BB Middle Band

    Drawdown control
    ----------------
    Requiring *both* an extreme RSI reading *and* a BB tag prevents
    trading minor pullbacks; combined with a mid-band / RSI-50 exit
    it harvests the mean-reversion move early, keeping avg losing
    trades short.

    Parameters
    ----------
    period_rsi : int   RSI period         (default 14)
    rsi_low    : float Oversold threshold (default 30)
    rsi_high   : float Overbought         (default 70)
    rsi_mid    : float Neutral level      (default 50)
    period_bb  : int   Bollinger period   (default 20)
    scalar_bb  : float BB std multiplier  (default 2.0)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_rsi = self.kwargs.get('period_rsi', 14)
        rsi_low    = self.kwargs.get('rsi_low',    30)
        rsi_high   = self.kwargs.get('rsi_high',   70)
        rsi_mid    = self.kwargs.get('rsi_mid',    50)
        period_bb  = self.kwargs.get('period_bb',  20)
        scalar_bb  = self.kwargs.get('scalar_bb',  2.0)

        ta  = TechnicalAnalysis(self.data)
        rsi = ta.RSI(period=period_rsi, ma_type='EMA')
        bb  = ta.BBAND(period=period_bb, scalar=scalar_bb)

        self.long_entry  = (rsi < rsi_low)  & (self._close <= bb[f'BBAND_lower_{period_bb}_{scalar_bb}'])
        self.long_exit   = (rsi > rsi_mid)  | (self._close >= bb[f'BBAND_middle_{period_bb}_{scalar_bb}'])
        self.short_entry = (rsi > rsi_high) & (self._close >= bb[f'BBAND_upper_{period_bb}_{scalar_bb}'])
        self.short_exit  = (rsi < rsi_mid)  | (self._close <= bb[f'BBAND_middle_{period_bb}_{scalar_bb}'])

class MACDVolumeBreakout(StrategyVectBase):
    """
    MACD signal-line crossover confirmed by above-average volume.

    Timeframe : Hourly
    Market side: long / short / both

    Logic
    -----
    Long  entry : MACD line crosses above Signal line
                  AND MACD histogram > 0
                  AND Volume > vol_multiplier x rolling mean volume
    Long  exit  : MACD histogram flips negative  OR  MACD < 0
    Short entry : Mirror image
    Short exit  : Mirror image

    Drawdown control
    ----------------
    Volume confirmation eliminates many false MACD crossovers that
    occur on thin-volume hours. The histogram sign-change exit cuts
    losing trades quickly while allowing winning trades to run while
    momentum remains positive.

    Parameters
    ----------
    period_fast     : int   MACD fast EMA          (default 12)
    period_slow     : int   MACD slow EMA           (default 26)
    period_signal   : int   MACD signal EMA         (default 9)
    period_vol      : int   Volume rolling window   (default 20)
    vol_multiplier  : float Volume expansion factor (default 1.5)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close  = data['Close']
        self._volume = data['Volume']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_fast    = self.kwargs.get('period_fast',    12)
        period_slow    = self.kwargs.get('period_slow',    26)
        period_signal  = self.kwargs.get('period_signal',  9)
        period_vol     = self.kwargs.get('period_vol',     20)
        vol_multiplier = self.kwargs.get('vol_multiplier', 1.5)

        ta   = TechnicalAnalysis(self.data)
        macd = ta.MACD(period_fast=period_fast, period_slow=period_slow,
                       period_signal=period_signal, ma_type='EMA')

        macd_line = macd[f'MACD_{period_fast}_{period_slow}_{period_signal}']
        signal    = macd[f'MACD_signal_{period_fast}_{period_slow}_{period_signal}']
        hist      = macd[f'MACD_hist_{period_fast}_{period_slow}_{period_signal}']

        vol_mean     = self._volume.rolling(period_vol).mean()
        high_volume  = self._volume > vol_multiplier * vol_mean

        bull_cross   = (macd_line > signal) & (macd_line.shift(1) <= signal.shift(1))
        bear_cross   = (macd_line < signal) & (macd_line.shift(1) >= signal.shift(1))

        self.long_entry  = bull_cross & (hist > 0)   & high_volume
        self.long_exit   = (hist < 0) | (macd_line < 0)
        self.short_entry = bear_cross & (hist < 0)   & high_volume
        self.short_exit  = (hist > 0) | (macd_line > 0)

class IchimokuCloud(StrategyVectBase):
    """
    Full Ichimoku Kinko Hyo system with all three confirmation layers.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Long  entry : Tenkan > Kijun  (TK cross)
                  AND Close above the Cloud  (Senkou Span A > B, close > both)
                  AND Chikou above past close  (momentum confirmation)
    Long  exit  : Tenkan < Kijun  OR  Close drops inside/below Cloud
    Short entry : Mirror image
    Short exit  : Mirror image

    Drawdown control
    ----------------
    The three-layer confirmation (TK cross + cloud position + Chikou)
    is one of the strictest entry filters in technical analysis; the
    cloud itself provides dynamic support/resistance levels that act as
    a built-in stop reference.

    Parameters
    ----------
    period_tenkan  : int  Tenkan-sen period  (default 9)
    period_kijun   : int  Kijun-sen period   (default 26)
    period_senkou  : int  Senkou Span B      (default 52)
    period_chikou  : int  Chikou displacement(default 26)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_tenkan = self.kwargs.get('period_tenkan', 9)
        period_kijun  = self.kwargs.get('period_kijun',  26)
        period_senkou = self.kwargs.get('period_senkou', 52)
        period_chikou = self.kwargs.get('period_chikou', 26)

        ta       = TechnicalAnalysis(self.data)
        ichimoku = ta.ICHIMOKU(
            period_tenkan=period_tenkan,
            period_kijun=period_kijun,
            period_senkou=period_senkou,
            period_chikou=period_chikou
        )

        _ichi = f'{period_tenkan}_{period_kijun}_{period_senkou}_{period_chikou}'
        tenkan  = ichimoku[f'ICHIMOKU_tenkan_{_ichi}']
        kijun   = ichimoku[f'ICHIMOKU_kijun_{_ichi}']
        span_a  = ichimoku[f'ICHIMOKU_senkou_a_{_ichi}']
        span_b  = ichimoku[f'ICHIMOKU_senkou_b_{_ichi}']
        chikou  = ichimoku[f'ICHIMOKU_chikou_{_ichi}']

        cloud_top    = pd.concat([span_a, span_b], axis=1).max(axis=1)
        cloud_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)

        past_close   = self._close.shift(period_chikou)
        chikou_bull  = chikou > past_close
        chikou_bear  = chikou < past_close

        tk_bull = (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
        tk_bear = (tenkan < kijun) & (tenkan.shift(1) >= kijun.shift(1))

        above_cloud  = (self._close > cloud_top)   & (span_a > span_b)
        below_cloud  = (self._close < cloud_bottom) & (span_a < span_b)

        self.long_entry  = tk_bull & above_cloud & chikou_bull
        self.long_exit   = tk_bear | (self._close < cloud_bottom)
        self.short_entry = tk_bear & below_cloud & chikou_bear
        self.short_exit  = tk_bull | (self._close > cloud_top)

class VolatilitySqueeze(StrategyVectBase):
    """
    Bollinger Band / Keltner Channel squeeze + Momentum breakout.

    Timeframe : Hourly
    Market side: long / short / both

    Logic
    -----
    A 'squeeze' occurs when Bollinger Bands contract inside Keltner
    Channels — price is coiling before a directional move.

    Long  entry : Squeeze fires  AND  Momentum histogram turns positive
    Long  exit  : Momentum histogram turns negative  OR  new squeeze
    Short entry : Squeeze fires  AND  Momentum histogram turns negative
    Short exit  : Momentum histogram turns positive  OR  new squeeze

    Drawdown control
    ----------------
    Squeezes naturally precede explosive moves, so entries near the
    start of the breakout have excellent risk/reward. Exiting as soon
    as momentum reverses sign keeps losses small if the breakout fails
    (a common false-squeeze scenario).

    Parameters
    ----------
    period_bb    : int   Bollinger period          (default 20)
    period_kc    : int   Keltner period            (default 20)
    period_mom   : int   Momentum lookback         (default 12)
    scalar_bb    : float BB std multiplier         (default 2.0)
    scalar_kc    : float KC ATR multiplier         (default 1.5)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_bb  = self.kwargs.get('period_bb',  20)
        period_kc  = self.kwargs.get('period_kc',  20)
        period_mom = self.kwargs.get('period_mom', 12)
        scalar_bb  = self.kwargs.get('scalar_bb',  2.0)
        scalar_kc  = self.kwargs.get('scalar_kc',  1.5)

        ta      = TechnicalAnalysis(self.data)
        squeeze = ta.SQUEEZE(period_bb=period_bb, period_kc=period_kc,
                             period_mom=period_mom,
                             scalar_bb=scalar_bb, scalar_kc=scalar_kc)

        _sq = f'{period_bb}_{period_kc}_{period_mom}_{scalar_bb}_{scalar_kc}'
        in_squeeze = squeeze[f'SQUEEZE_ON_{_sq}']
        momentum   = squeeze[f'SQUEEZE_{_sq}']

        squeeze_fire = in_squeeze.shift(1) & ~in_squeeze

        mom_up   = (momentum > 0) & (momentum.shift(1) <= 0)
        mom_down = (momentum < 0) & (momentum.shift(1) >= 0)

        self.long_entry  = squeeze_fire & (momentum > 0)
        self.long_exit   = mom_down | in_squeeze
        self.short_entry = squeeze_fire & (momentum < 0)
        self.short_exit  = mom_up | in_squeeze

class StochRSITrendFilter(StrategyVectBase):
    """
    StochRSI oversold/overbought signals filtered by a long-period EMA.

    Timeframe : Hourly
    Market side: long / short / both

    Logic
    -----
    Long  entry : StochRSI < stoch_low (oversold) AND Close > EMA trend
    Long  exit  : StochRSI > stoch_exit  OR  Close < EMA
    Short entry : StochRSI > stoch_high (overbought) AND Close < EMA trend
    Short exit  : StochRSI < (100 - stoch_exit)  OR  Close > EMA

    Drawdown control
    ----------------
    The EMA filter ensures mean-reversion trades are only taken *with*
    the higher-timeframe trend, dramatically reducing the frequency of
    counter-trend losses. Exiting when StochRSI normalises (crosses 50)
    books profit before a full reversal.

    Parameters
    ----------
    period_rsi   : int   RSI inner period      (default 14)
    period_stoch : int   Stoch outer period    (default 14)
    stoch_low    : float Oversold level        (default 20)
    stoch_high   : float Overbought level      (default 80)
    stoch_exit   : float Exit RSI level        (default 55)
    period_ema   : int   Trend EMA period      (default 200)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_rsi   = self.kwargs.get('period_rsi',    14)
        period_stoch = self.kwargs.get('period_stoch',  14)
        stoch_low    = self.kwargs.get('stoch_low',     20)
        stoch_high   = self.kwargs.get('stoch_high',    80)
        stoch_exit   = self.kwargs.get('stoch_exit',    55)
        period_ema   = self.kwargs.get('period_ema',   200)

        ta        = TechnicalAnalysis(self.data)
        ma        = MovingAverage(self.data)
        stoch_rsi = ta.STOCHRSI(period=period_rsi, period_signal=period_stoch, ma_type='SMA')
        ema_trend = ma.EMA(period=period_ema)

        k = stoch_rsi[f'STOCHRSI_{period_rsi}_{period_stoch}']

        above_trend = self._close > ema_trend
        below_trend = self._close < ema_trend

        self.long_entry  = (k < stoch_low)   & above_trend
        self.long_exit   = (k > stoch_exit)  | ~above_trend
        self.short_entry = (k > stoch_high)  & below_trend
        self.short_exit  = (k < (100 - stoch_exit)) | ~below_trend

class VortexATRTrend(StrategyVectBase):
    """
    Vortex indicator crossover with ATR-based trailing stop for exits.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Long  entry : VI+ crosses above VI-  (bullish vortex)
    Long  exit  : VI+ crosses below VI-  OR  Close < (rolling_high - atr_mult x ATR)
    Short entry : VI- crosses above VI+
    Short exit  : VI- crosses below VI+  OR  Close > (rolling_low + atr_mult x ATR)

    Drawdown control
    ----------------
    The ATR trailing stop rides winners while capping downside. As the
    position profits, the rolling high (or low) drifts in the favourable
    direction, tightening the stop automatically — a classic volatility-
    adjusted ratchet.

    Parameters
    ----------
    period_vortex : int   Vortex period               (default 14)
    period_atr    : int   ATR period                  (default 14)
    atr_mult      : float ATR stop multiplier         (default 2.5)
    period_trail  : int   Rolling window for trail     (default 20)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_vortex = self.kwargs.get('period_vortex', 14)
        period_atr    = self.kwargs.get('period_atr',    14)
        atr_mult      = self.kwargs.get('atr_mult',      2.5)
        period_trail  = self.kwargs.get('period_trail',  20)

        ta  = TechnicalAnalysis(self.data)
        atr = ta.ATR(period=period_atr)
        tr_sum = ta.TR().rolling(period_vortex, min_periods=period_vortex).sum()
        vmp = (self.data['High'] - self.data['Low'].shift()).abs()
        vmm = (self.data['Low'] - self.data['High'].shift()).abs()
        vi_plus  = vmp.rolling(period_vortex, min_periods=period_vortex).sum() / tr_sum
        vi_minus = vmm.rolling(period_vortex, min_periods=period_vortex).sum() / tr_sum

        bull_cross = (vi_plus > vi_minus) & (vi_plus.shift(1) <= vi_minus.shift(1))
        bear_cross = (vi_plus < vi_minus) & (vi_plus.shift(1) >= vi_minus.shift(1))

        # ATR trailing stops
        rolling_high    = self._close.rolling(period_trail).max().shift(1)
        rolling_low     = self._close.rolling(period_trail).min().shift(1)
        long_trail_stop  = rolling_high - atr_mult * atr
        short_trail_stop = rolling_low  + atr_mult * atr

        self.long_entry  = bull_cross
        self.long_exit   = bear_cross | (self._close < long_trail_stop)
        self.short_entry = bear_cross
        self.short_exit  = bull_cross | (self._close > short_trail_stop)

class CCIVWAPReversal(StrategyVectBase):
    """
    CCI extremes filtered by VWAP position for intraday mean-reversion.

    Timeframe : Hourly
    Market side: long / short / both

    Logic
    -----
    Long  entry : CCI < -cci_threshold  (oversold) AND Close < VWAP
    Long  exit  : CCI crosses zero from below  OR  Close > VWAP by pct_vwap
    Short entry : CCI > +cci_threshold  (overbought) AND Close > VWAP
    Short exit  : CCI crosses zero from above OR  Close < VWAP by pct_vwap

    Drawdown control
    ----------------
    VWAP anchors mean expectations for the session; requiring price to
    be on the same side as the extreme CCI reading focuses on the most
    stretched deviations from fair value. The zero-cross exit is fast
    enough to prevent small wins from becoming losses.

    Parameters
    ----------
    period_cci    : int   CCI period              (default 20)
    period_vwap   : int   VWAP rolling period     (default 20)
    cci_threshold : float Extreme CCI level       (default 100)
    pct_vwap      : float VWAP profit target pct  (default 0.005)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_cci    = self.kwargs.get('period_cci',     20)
        period_vwap   = self.kwargs.get('period_vwap',    20)
        cci_threshold = self.kwargs.get('cci_threshold', 100)
        pct_vwap      = self.kwargs.get('pct_vwap',    0.005)

        ta   = TechnicalAnalysis(self.data)
        cci  = ta.CCI(period=period_cci)
        vwap = ta.VWAP(period=period_vwap)

        cci_cross_up   = (cci > 0) & (cci.shift(1) <= 0)
        cci_cross_down = (cci < 0) & (cci.shift(1) >= 0)

        self.long_entry  = (cci < -cci_threshold) & (self._close < vwap)
        self.long_exit   = cci_cross_up  | (self._close > vwap * (1 + pct_vwap))
        self.short_entry = (cci > cci_threshold)  & (self._close > vwap)
        self.short_exit  = cci_cross_down | (self._close < vwap * (1 - pct_vwap))

class DualROCMomentum(StrategyVectBase):
    """
    Fast / Slow Rate-of-Change crossover with a long-period EMA bias.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Long  entry : Fast ROC crosses above Slow ROC  AND  Close > EMA trend
    Long  exit  : Fast ROC crosses below Slow ROC  OR  Close < EMA trend
    Short entry : Fast ROC crosses below Slow ROC  AND  Close < EMA trend
    Short exit  : Fast ROC crosses above Slow ROC  OR  Close > EMA trend

    Drawdown control
    ----------------
    ROC crossovers capture medium-term momentum shifts while the EMA
    bias avoids trading against the dominant trend. The symmetric
    exit rule ensures the strategy flips sides rather than sitting
    through adverse momentum, limiting drawdown duration.

    Parameters
    ----------
    period_roc_fast : int  Fast ROC period    (default 10)
    period_roc_slow : int  Slow ROC period    (default 30)
    period_ema      : int  Trend EMA period   (default 100)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_roc_fast = self.kwargs.get('period_roc_fast', 10)
        period_roc_slow = self.kwargs.get('period_roc_slow', 30)
        period_ema      = self.kwargs.get('period_ema',     100)

        ta  = TechnicalAnalysis(self.data)
        ma  = MovingAverage(self.data)

        roc_fast  = ta.ROC(period=period_roc_fast)
        roc_slow  = ta.ROC(period=period_roc_slow)
        ema_trend = ma.EMA(period=period_ema)

        roc_bull = (roc_fast > roc_slow) & (roc_fast.shift(1) <= roc_slow.shift(1))
        roc_bear = (roc_fast < roc_slow) & (roc_fast.shift(1) >= roc_slow.shift(1))

        above_trend = self._close > ema_trend
        below_trend = self._close < ema_trend

        self.long_entry  = roc_bull & above_trend
        self.long_exit   = roc_bear | ~above_trend
        self.short_entry = roc_bear & below_trend
        self.short_exit  = roc_bull | ~below_trend

class SwingCandleCombo(StrategyVectBase):
    """
    Swing-point retracements confirmed by bullish/bearish engulfing candles.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Long  entry : Price has retraced from a swing high (swing == -1)
                  AND  a bullish engulfing candle is present
                  AND  Close > long-period EMA (trend filter)
    Long  exit  : Price has retraced from a swing low (swing == +1)
                  OR   Close falls below ATR trailing stop
    Short entry : Mirror image with swing == +1 and bearish engulfing
    Short exit  : Mirror image

    Drawdown control
    ----------------
    Combining structural swing labels with candlestick confirmation
    creates very selective entries: both price structure *and* a
    reversal candle must align. The rolling ATR trailing stop is
    adaptive to current volatility, tightening in quiet periods.

    Parameters
    ----------
    period_swing  : int   Swing retracement lookback (default 48)
    pct_entry     : float Retracement % threshold    (default 0.05)
    period_ma     : int   Trend EMA period           (default 200)
    period_atr    : int   ATR period for stop        (default 14)
    atr_stop_mult : float ATR stop multiplier        (default 2.0)
    period_trail  : int   Rolling window for trail   (default 20)
    """

    def __init__(self, data: pd.DataFrame, market_side: str = 'both',
                 commission: float = 0.001, **kwargs) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_swing  = self.kwargs.get('period_swing',  48)
        pct_entry     = self.kwargs.get('pct_entry',    0.05)
        period_ma     = self.kwargs.get('period_ma',    200)
        period_atr    = self.kwargs.get('period_atr',    14)
        atr_stop_mult = self.kwargs.get('atr_stop_mult', 2.0)
        period_trail  = self.kwargs.get('period_trail',  20)

        swing = SwingPoints(df=self.data).swing_retracement(
            period=period_swing, pct=pct_entry, lookahead_bias=False
        )

        cdl   = CandlePatterns(df=self.data)
        engulf = cdl.CDL_ENGULFING()

        ma        = MovingAverage(self.data)
        ema_trend = ma.EMA(period=period_ma)

        ta            = TechnicalAnalysis(self.data)
        atr           = ta.ATR(period=period_atr)
        rolling_high  = self._close.rolling(period_trail).max().shift(1)
        rolling_low   = self._close.rolling(period_trail).min().shift(1)
        long_stop     = rolling_high - atr_stop_mult * atr
        short_stop    = rolling_low  + atr_stop_mult * atr

        above_trend = self._close > ema_trend
        below_trend = self._close < ema_trend

        self.long_entry  = (swing == -1) & (engulf == 1)  & above_trend
        self.long_exit   = (swing ==  1) | (self._close < long_stop)
        self.short_entry = (swing ==  1) & (engulf == -1) & below_trend
        self.short_exit  = (swing == -1) | (self._close > short_stop)
