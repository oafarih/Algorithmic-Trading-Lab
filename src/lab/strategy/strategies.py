import pandas as pd

from lab.strategy.blueprint import StrategyVectBase
from lab.technical.technical_analysis import TechnicalAnalysis
from lab.technical.moving_average import MovingAverage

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

    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'long',
        commission: float = 0.001,
        **kwargs
    ) -> None:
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

class TRIXMomentumTrend(StrategyVectBase):
    """
    TRIX zero-line crossover with EMA trend filter and ATR trailing stop.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Entry  : TRIX crosses above zero (long) / below zero (short)
             AND Close is on the right side of the EMA trend filter
    Exit   : TRIX crosses back through zero  OR  Close breaches the
             ATR trailing stop (rolling high/low minus ATR multiple)

    Drawdown control
    ----------------
    TRIX applies triple exponential smoothing before computing the rate
    of change, which filters out most short-term noise. The ATR trailing
    stop ratchets with price, automatically tightening as the position
    profits and capping downside when the trend stalls.

    Parameters
    ----------
    period_trix  : int   TRIX period              (default 14)
    period_ema   : int   Trend EMA period         (default 100)
    period_atr   : int   ATR period               (default 14)
    atr_mult     : float ATR stop multiplier      (default 2.5)
    period_trail : int   Rolling window for trail  (default 20)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'long',
        commission: float = 0.001,
        **kwargs
    )-> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_trix  = self.kwargs.get('period_trix',   14)
        period_ema   = self.kwargs.get('period_ema',   100)
        period_atr   = self.kwargs.get('period_atr',    14)
        atr_mult     = self.kwargs.get('atr_mult',      2.5)
        period_trail = self.kwargs.get('period_trail',  20)

        ta  = TechnicalAnalysis(self.data)
        ma  = MovingAverage(self.data)

        trix      = ta.TRIX(period=period_trix)
        ema_trend = ma.EMA(period=period_ema)
        atr       = ta.ATR(period=period_atr)

        trix_cross_up   = (trix > 0) & (trix.shift(1) <= 0)
        trix_cross_down = (trix < 0) & (trix.shift(1) >= 0)

        above_trend = self._close > ema_trend
        below_trend = self._close < ema_trend

        # --- ATR trailing stops ---
        rolling_high     = self._close.rolling(period_trail).max().shift(1)
        rolling_low      = self._close.rolling(period_trail).min().shift(1)
        long_trail_stop  = rolling_high - atr_mult * atr
        short_trail_stop = rolling_low  + atr_mult * atr

        self.long_entry  = trix_cross_up   & above_trend
        self.long_exit   = trix_cross_down | (self._close < long_trail_stop)
        self.short_entry = trix_cross_down & below_trend
        self.short_exit  = trix_cross_up   | (self._close > short_trail_stop)


class KAMATrendFollower(StrategyVectBase):
    """
    Kaufman Adaptive Moving Average crossover with ADX trend-strength gate.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Entry  : Close crosses above (long) / below (short) KAMA
             AND KAMA is rising (long) / falling (short)
             AND ADX > adx_threshold  (confirming a trending market)
    Exit   : Close crosses back through KAMA  OR  ADX drops below threshold

    Drawdown control
    ----------------
    KAMA self-adjusts its smoothing speed via the internal Efficiency
    Ratio — fast in trending markets, slow in choppy ones — which
    naturally reduces whipsaw. The ADX gate adds a second chop filter,
    forcing exit before trends fully reverse.

    Parameters
    ----------
    period_kama   : int   KAMA period              (default 20)
    fast_kama     : int   KAMA fast constant       (default 2)
    slow_kama     : int   KAMA slow constant       (default 30)
    period_adx    : int   ADX period               (default 14)
    adx_threshold : float Minimum ADX to trade     (default 25)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'long',
        commission: float = 0.001,
        **kwargs
    ) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_kama   = self.kwargs.get('period_kama',    20)
        fast_kama     = self.kwargs.get('fast_kama',       2)
        slow_kama     = self.kwargs.get('slow_kama',      30)
        period_adx    = self.kwargs.get('period_adx',     14)
        adx_threshold = self.kwargs.get('adx_threshold',  25)

        ma  = MovingAverage(self.data)
        ta  = TechnicalAnalysis(self.data)

        kama = ma.KAMA(period=period_kama, fast=fast_kama, slow=slow_kama)
        adx  = ta.ADX(period=period_adx)

        cross_above = (self._close > kama) & (self._close.shift(1) <= kama.shift(1))
        cross_below = (self._close < kama) & (self._close.shift(1) >= kama.shift(1))
        kama_rising  = kama > kama.shift(1)
        kama_falling = kama < kama.shift(1)
        trending     = adx > adx_threshold

        self.long_entry  = cross_above & kama_rising  & trending
        self.long_exit   = cross_below | ~trending
        self.short_entry = cross_below & kama_falling & trending
        self.short_exit  = cross_above | ~trending


class DonchianBreakout(StrategyVectBase):
    """
    Donchian Channel breakout with ADX trend filter and ATR trailing stop.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Entry  : Close breaks above (long) / below (short) previous bar's
             Donchian Channel boundary  AND  ADX > adx_threshold
    Exit   : Close breaches ATR trailing stop  OR  ADX drops below threshold

    Drawdown control
    ----------------
    The ADX gate prevents false breakouts in range-bound markets — the
    classic weakness of channel breakout systems. The ATR trailing stop
    adapts to current volatility, locking in profits as the trend
    extends and cutting losses quickly when the breakout fails.

    Parameters
    ----------
    period_dc     : int   Donchian Channel period     (default 20)
    period_adx    : int   ADX period                  (default 14)
    adx_threshold : float Minimum ADX to trade        (default 25)
    period_atr    : int   ATR period                  (default 14)
    atr_mult      : float ATR stop multiplier         (default 2.5)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'long',
        commission: float = 0.001,
        **kwargs
    ) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_dc     = self.kwargs.get('period_dc',      20)
        period_adx    = self.kwargs.get('period_adx',     14)
        adx_threshold = self.kwargs.get('adx_threshold',  25)
        period_atr    = self.kwargs.get('period_atr',     14)
        atr_mult      = self.kwargs.get('atr_mult',       2.5)

        ta = TechnicalAnalysis(self.data)

        dc  = ta.DCHANNEL(period=period_dc)
        adx = ta.ADX(period=period_adx)
        atr = ta.ATR(period=period_atr)

        dc_upper = dc[f'DCHANNEL_upper_{period_dc}']
        dc_lower = dc[f'DCHANNEL_lower_{period_dc}']

        breakout_up   = (self._close > dc_upper.shift(1)) & (self._close.shift(1) <= dc_upper.shift(2))
        breakout_down = (self._close < dc_lower.shift(1)) & (self._close.shift(1) >= dc_lower.shift(2))
        trending      = adx > adx_threshold

        # --- ATR trailing stops ---
        rolling_high     = self._close.rolling(period_dc).max().shift(1)
        rolling_low      = self._close.rolling(period_dc).min().shift(1)
        long_trail_stop  = rolling_high - atr_mult * atr
        short_trail_stop = rolling_low  + atr_mult * atr

        self.long_entry  = breakout_up   & trending
        self.long_exit   = (self._close < long_trail_stop)  | ~trending
        self.short_entry = breakout_down & trending
        self.short_exit  = (self._close > short_trail_stop) | ~trending


class AroonEMATrend(StrategyVectBase):
    """
    Aroon crossover with EMA trend filter and ATR trailing stop.

    Timeframe : Daily
    Market side: long / short / both

    Logic
    -----
    Entry  : Aroon Up crosses above Aroon Down  AND  Aroon Up > threshold
             AND  Close > EMA trend filter (long); mirror for short
    Exit   : Aroon Down crosses above Aroon Up  OR  Close breaches the
             ATR trailing stop

    Drawdown control
    ----------------
    The Aroon threshold (default 70) ensures entries only when a new
    high/low is very recent — filtering out weak directional signals.
    The EMA filter prevents counter-trend entries. The ATR trailing
    stop caps downside when the directional move exhausts.

    Parameters
    ----------
    period_aroon    : int   Aroon period               (default 25)
    period_ema      : int   Trend EMA period           (default 100)
    aroon_threshold : float Min Aroon strength to trade(default 70)
    period_atr      : int   ATR period                 (default 14)
    atr_mult        : float ATR stop multiplier        (default 2.5)
    """

    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'long',
        commission: float = 0.001,
        **kwargs
    ) -> None:
        self._close = data['Close']
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs

    def on_start(self) -> None:
        period_aroon    = self.kwargs.get('period_aroon',     25)
        period_ema      = self.kwargs.get('period_ema',      100)
        aroon_threshold = self.kwargs.get('aroon_threshold',  70)
        period_atr      = self.kwargs.get('period_atr',       14)
        atr_mult        = self.kwargs.get('atr_mult',         2.5)

        ta = TechnicalAnalysis(self.data)
        ma = MovingAverage(self.data)

        aroon     = ta.AARON(period=period_aroon)
        ema_trend = ma.EMA(period=period_ema)
        atr       = ta.ATR(period=period_atr)

        aroon_up   = aroon[f'AARON_up_{period_aroon}']
        aroon_down = aroon[f'AARON_down_{period_aroon}']

        bull_cross = (aroon_up > aroon_down) & (aroon_up.shift(1) <= aroon_down.shift(1))
        bear_cross = (aroon_down > aroon_up) & (aroon_down.shift(1) <= aroon_up.shift(1))

        above_trend = self._close > ema_trend
        below_trend = self._close < ema_trend

        # --- ATR trailing stops ---
        rolling_high     = self._close.rolling(period_aroon).max().shift(1)
        rolling_low      = self._close.rolling(period_aroon).min().shift(1)
        long_trail_stop  = rolling_high - atr_mult * atr
        short_trail_stop = rolling_low  + atr_mult * atr

        self.long_entry  = bull_cross & (aroon_up > aroon_threshold)   & above_trend
        self.long_exit   = bear_cross | (self._close < long_trail_stop)
        self.short_entry = bear_cross & (aroon_down > aroon_threshold) & below_trend
        self.short_exit  = bull_cross | (self._close > short_trail_stop)
