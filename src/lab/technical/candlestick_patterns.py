from typing import Tuple

import pandas as pd
import numpy as np

class CandlePatterns:
    """Class to identify various candlestick patterns in OHLCV data"""

    def __init__(self, df: pd.DataFrame) -> None:
        """
        Initialize with OHLCV DataFrame for candlestick pattern detection.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame with Open, High, Low, Close, Volume.
        """
        self.df = df

        self._index = df.index
        self._open = df['Open']
        self._high = df['High']
        self._low = df['Low']
        self._close = df['Close']
        self._volume = df['Volume']

        self.cdl_range = self.df['High'] - self.df['Low']
        self.cdl_body = (self.df['Open'] - self.df['Close']).abs()
        self.cdl_move = (self.df['Close'] - self.df['Open']).apply(np.sign)
        self.cdl_wick_upper = self.df['High'] - self.df[['Open', 'Close']].max(axis=1)
        self.cdl_wick_lower = self.df[['Open', 'Close']].min(axis=1) - self.df['Low']

        self.cdl_patterns = [
            'CDL_DOJI', 'CDL_HAMMER', 'CDL_MARUBOZU', 'CDL_SPINNING', 'CDL_PIN',
            'CDL_INSIDE', 'CDL_OUTSIDE', 'CDL_ENGULFING', 'CDL_PIERCING',
            'CDL_3ENGULFING', 'CDL_3PIERCING', 'CDL_STAR', 'CDL_ADVANCEBLOCK',
            'CDL_TASUKIGAP', 'CDL_SANDWICH', 'CDL_CONS', 'CDL_LINESTR',
            'CDL_3RISING', 'CDL_3FALLING', 'CDL_HIKKAKE', 'CDL_FVG'
        ]

    def CDL_DOJI(self, pct: float = 0.05, n: int = 5) -> pd.Series:
        '''
        Doji Candle

        Parameters
        ----------
        pct : float
            The percentage to calculate the doji candle.
        n : int
            The multiplier to calculate the doji candle.

        Returns
        -------
        series : pd.Series
            The doji candle signal.
        '''
        doji = self.cdl_body <= (pct * self.cdl_range)
        doji_dragonfly = doji & (self.cdl_range > (n * self.cdl_wick_upper))
        doji_gravestone = doji & (self.cdl_range > (n * self.cdl_wick_lower))

        series = pd.Series('', index=self.df.index)
        series.loc[doji] = 'doji'
        series.loc[doji_dragonfly] = 'doji_dragonfly'
        series.loc[doji_gravestone] = 'doji_gravestone'
        series.name = 'CDL_DOJI'
        return series

    def CDL_HAMMER(self, pct_rng: Tuple[float, float] = (0.05, 0.15), n: int = 50) -> pd.Series:
        '''
        Hammer Candle

        Parameters
        ----------
        pct_rng : Tuple[float, float]
            The percentage range to calculate the hammer candle.
        n : int
            The multiplier to calculate the hammer candle.

        Returns
        -------
        series : pd.Series
            The hammer candle signal.
        '''
        hammer_up = ((pct_rng[0] * self.cdl_range) <= self.cdl_body)\
                    & ((pct_rng[1] * self.cdl_range) >= self.cdl_body)\
                    & ((n * self.cdl_wick_upper) <= self.cdl_range)
        hammer_down = ((pct_rng[0] * self.cdl_range) <= self.cdl_body)\
                    & ((pct_rng[1] * self.cdl_range) >= self.cdl_body)\
                    & ((n * self.cdl_wick_lower) <= self.cdl_range)

        series = pd.Series('', index=self.df.index)
        series.loc[hammer_up] = 'hammer_bull'
        series.loc[hammer_down] = 'hammer_bear'
        series.name = 'CDL_HAMMER'
        return series

    def CDL_MARUBOZU(self, pct: float = 0.8) -> pd.Series:
        '''
        Marubozu Candle

        Parameters
        ----------
        pct : float
            The percentage to calculate the marubozu candle.

        Returns
        -------
        series : pd.Series
            The marubozu candle signal.
        '''
        marubozu_up = (self.cdl_body >= (pct * self.cdl_range))\
                    & (self.cdl_move == 1)
        marubozu_down = (self.cdl_body >= (pct * self.cdl_range))\
                        & (self.cdl_move == -1)
        marubozu_close = (self.cdl_wick_lower == 0) | (self.cdl_wick_upper == 0)

        series = pd.Series('', index=self.df.index)
        series.loc[marubozu_up] = 'marubozu_bull'
        series.loc[marubozu_down] = 'marubozu_bear'
        series.loc[marubozu_up & marubozu_close] = 'marubozu_close_bull'
        series.loc[marubozu_down & marubozu_close] = 'marubozu_close_bear'
        series.name = 'CDL_MARUBOZU'
        return series

    def CDL_SPINNING(self, pct_rng: Tuple[float, float] = (0.05, 0.3), n: int = 100) -> pd.Series:
        '''
        Spinning Candle

        Parameters
        ----------
        pct_rng : Tuple[float, float]
            The percentage range to calculate the spinning candle.
        n : int
            The multiplier to calculate the spinning candle.

        Returns
        -------
        series : pd.Series
            The spinning candle signal.
        '''
        r = self.cdl_body / self.cdl_range
        equilibrium = (1 - r) / 2
        spinning = ((pct_rng[0] * self.cdl_range) < self.cdl_body)\
                    & ((pct_rng[1] * self.cdl_range) >= self.cdl_body)\
                    & (self.cdl_wick_upper <= (equilibrium + 1/n) * self.cdl_range)\
                    & (self.cdl_wick_lower <= (equilibrium + 1/n) * self.cdl_range)\
                    & (self.cdl_wick_upper >= (equilibrium - 1/n) * self.cdl_range)\
                    & (self.cdl_wick_lower >= (equilibrium - 1/n) * self.cdl_range)

        series = pd.Series('', index=self.df.index)
        series.loc[spinning] = 'spinning'
        series.name = 'CDL_SPINNING'
        return series

    def CDL_PIN(self, pct_rng: Tuple[float, float] = (0.05, 0.2), n_rng: Tuple[int, int] = (10, 20)) -> pd.Series:
        '''
        Pin Candle

        Parameters
        ----------
        pct_rng : Tuple[float, float]
            The percentage range to calculate the pin candle.
        n_rng : Tuple[int, int]
            The range to calculate the pin candle.

        Returns
        -------
        series : pd.Series
            The pin candle signal.
        '''
        pin_up = ((pct_rng[0] * self.cdl_range) <= self.cdl_body)\
                & ((pct_rng[1] * self.cdl_range) >= self.cdl_body)\
                & ((n_rng[0] * self.cdl_wick_upper) <= self.cdl_range)\
                & ((n_rng[1] * self.cdl_wick_upper) >= self.cdl_range)
        pin_down = ((pct_rng[0] * self.cdl_range) <= self.cdl_body)\
                    & ((pct_rng[1] * self.cdl_range) >= self.cdl_body)\
                    & ((n_rng[0] * self.cdl_wick_lower) <= self.cdl_range)\
                    & ((n_rng[1] * self.cdl_wick_lower) >= self.cdl_range)

        series = pd.Series('', index=self.df.index)
        series.loc[pin_up] = 'pin_up'
        series.loc[pin_down] = 'pin_down'
        series.name = 'CDL_PIN'
        return series

    def CDL_INSIDE(self) -> pd.Series:
        '''
        Inside Candle

        Returns
        -------
        series : pd.Series
            The inside candle signal.
        '''
        inside_up = (self.df['High'] < self.df['High'].shift())\
                    & (self.df['Low'] > self.df['Low'].shift())\
                    & (self.cdl_body < self.cdl_body.shift())\
                    & (self.cdl_move == 1) & (self.cdl_move.shift() == -1)
        inside_down = (self.df['High'] < self.df['High'].shift())\
                    & (self.df['Low'] > self.df['Low'].shift())\
                    & (self.cdl_body < self.cdl_body.shift())\
                    & (self.cdl_move == -1) & (self.cdl_move.shift() == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[inside_up] = 'inside_bull'
        series.loc[inside_down] = 'inside_bear'
        series.name = 'CDL_INSIDE'
        return series

    def CDL_OUTSIDE(self) -> pd.Series:
        '''
        Outside Candle

        Returns
        -------
        series : pd.Series
            The outside candle signal.
        '''
        outside_up = (self.df['High'] > self.df['High'].shift())\
                    & (self.df['Low'] < self.df['Low'].shift())\
                    & (self.cdl_body > self.cdl_body.shift())\
                    & (self.cdl_move == 1) & (self.cdl_move.shift() == -1)
        outside_down = (self.df['High'] > self.df['High'].shift())\
                    & (self.df['Low'] < self.df['Low'].shift())\
                    & (self.cdl_body > self.cdl_body.shift())\
                    & (self.cdl_move == -1) & (self.cdl_move.shift() == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[outside_up] = 'outside_bull'
        series.loc[outside_down] = 'outside_bear'
        series.name = 'CDL_OUTSIDE'
        return series

    def CDL_ENGULFING(self) -> pd.Series:
        '''
        Engulfing Candle

        Returns
        -------
        series : pd.Series
            The engulfing candle signal.
        '''
        engulfing = (self.df['High'] > self.df['High'].shift())\
                    & (self.df['Low'] < self.df['Low'].shift())\
                    & (self.cdl_body > self.cdl_body.shift())
        engulfing_up = engulfing & (self.cdl_move == 1) & (self.cdl_move.shift() == -1)
        engulfing_down = engulfing & (self.cdl_move == -1) & (self.cdl_move.shift() == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[engulfing_up] = 'engulfing_bull'
        series.loc[engulfing_down] = 'engulfing_bear'
        series.name = 'CDL_ENGULFING'
        return series

    def CDL_PIERCING(self) -> pd.Series:
        '''
        Piercing Candle

        Returns
        -------
        series : pd.Series
            The piercing candle signal.
        '''
        piercing_up = (self.cdl_body >= 0.5 * self.cdl_body.shift())\
                        & (self.cdl_body <= self.cdl_body.shift())\
                        & (self.cdl_move == 1) & (self.cdl_move.shift() == -1)
        piercing_down = (self.cdl_body >= 0.5 * self.cdl_body.shift())\
                        & (self.cdl_body <= self.cdl_body.shift())\
                        & (self.cdl_move == -1) & (self.cdl_move.shift() == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[piercing_up] = 'piercing_bull'
        series.loc[piercing_down] = 'piercing_bear'
        series.name = 'CDL_PIERCING'
        return series

    def CDL_3ENGULFING(self) -> pd.Series:
        '''
        Three Engulfing Candle

        Returns
        -------
        series : pd.Series
            The three engulfing candle signal.
        '''
        three_engulfing_up = (self.cdl_body >= 2 * self.cdl_body.shift(2))\
                        & (self.cdl_body.shift() >= 2 * self.cdl_body.shift(2))\
                        & (self.cdl_move == 1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == -1)
        three_engulfing_down = (self.cdl_body >= 2 * self.cdl_body.shift(2))\
                        & (self.cdl_body.shift() >= 2 * self.cdl_body.shift(2))\
                        & (self.cdl_move == -1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[three_engulfing_up] = 'three_engulfing_bull'
        series.loc[three_engulfing_down] = 'three_engulfing_bear'
        series.name = 'CDL_3ENGULFING'
        return series

    def CDL_3PIERCING(self) -> pd.Series:
        '''
        Three Piercing Candle

        Returns
        -------
        series : pd.Series
            The three piercing candle signal.
        '''
        three_piercing_up = (self.cdl_body >= 0.05 * self.cdl_body.shift(2))\
                        & (self.cdl_body <= 0.4 * self.cdl_body.shift(2))\
                        & (self.cdl_body.shift() >= 0.5 * self.cdl_body.shift(2))\
                        & (self.cdl_body.shift() <= 0.6 * self.cdl_body.shift(2))\
                        & (self.cdl_move == 1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == -1)
        three_piercing_down = (self.cdl_body >= 0.05 * self.cdl_body.shift(2))\
                        & (self.cdl_body <= 0.4 * self.cdl_body.shift(2))\
                        & (self.cdl_body.shift() >= 0.5 * self.cdl_body.shift(2))\
                        & (self.cdl_body.shift() <= 0.6 * self.cdl_body.shift(2))\
                        & (self.cdl_move == -1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[three_piercing_up] = 'three_piercing_bull'
        series.loc[three_piercing_down] = 'three_piercing_bear'
        series.name = 'CDL_3PIERCING'
        return series

    def CDL_STAR(self, n: int = 5) -> pd.Series:
        '''
        Morning/Evening Star Candle

        Parameters
        ----------
        n : int
            The multiplier to calculate the star candle.

        Returns
        -------
        series : pd.Series
            The star candle signal.
        '''
        star_up = (n * self.cdl_body.shift() <= self.cdl_body)\
                & (n * self.cdl_body.shift() <= self.cdl_body.shift(2))\
                & (self.cdl_move == 1) & (self.cdl_move.shift(2) == -1)
        star_down = (n * self.cdl_body.shift() <= self.cdl_body)\
                    & (n * self.cdl_body.shift() <= self.cdl_body.shift(2))\
                    & (self.cdl_move == -1) & (self.cdl_move.shift(2) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[star_up] = 'evening_star'
        series.loc[star_down] = 'morning_star'
        series.name = 'CDL_STAR'
        return series

    def CDL_ADVANCEBLOCK(self) -> pd.Series:
        '''
        Advance Block Candle

        Returns
        -------
        series : pd.Series
            The advance block candle signal.
        '''
        advance_up = (self.cdl_body < self.cdl_body.shift())\
                    & (self.cdl_body.shift() < self.cdl_body.shift(2))\
                    & (self.cdl_move == -1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == -1)
        advance_down = (self.cdl_body < self.cdl_body.shift())\
                    & (self.cdl_body.shift() < self.cdl_body.shift(2))\
                    & (self.cdl_move == 1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[advance_up] = 'advance_block_bull'
        series.loc[advance_down] = 'advance_block_bear'
        series.name = 'CDL_ADVANCEBLOCK'
        return series

    def CDL_TASUKIGAP(self) -> pd.Series:
        '''
        Tasuki Gap Candle

        Returns
        -------
        series : pd.Series
            The tasuki gap candle signal.
        '''
        tasuki_up = (self.cdl_body > self.cdl_body.shift())\
                    & (self.cdl_body < self.cdl_body.shift()+self.cdl_body.shift(2))\
                    & (self.cdl_move == 1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == -1)
        tasuki_down = (self.cdl_body > self.cdl_body.shift())\
                    & (self.cdl_body < self.cdl_body.shift()+self.cdl_body.shift(2))\
                    & (self.cdl_move == -1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[tasuki_up] = 'tasuki_gap_bull'
        series.loc[tasuki_down] = 'tasuki_gap_bear'
        series.name = 'CDL_TASUKIGAP'
        return series

    def CDL_SANDWICH(self) -> pd.Series:
        '''
        Sandwich Candle

        Returns
        -------
        series : pd.Series
            The sandwich candle signal.
        '''
        sandwich_up = (self.cdl_body.shift() < self.cdl_body)\
                    & (self.cdl_body.shift() < self.cdl_body.shift(2))\
                    & (self.cdl_move == 1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == 1)
        sandwich_down = (self.cdl_body.shift() < self.cdl_body)\
                    & (self.cdl_body.shift() < self.cdl_body.shift(2))\
                    & (self.cdl_move == -1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == -1)

        series = pd.Series('', index=self.df.index)
        series.loc[sandwich_up] = 'sandwich_bull'
        series.loc[sandwich_down] = 'sandwich_bear'
        series.name = 'CDL_SANDWICH'
        return series

    def CDL_CONS(self, pct: float = 0.5) -> pd.Series:
        '''
        Three Consecutive Candle

        Parameters
        ----------
        pct : float
            The percentage to calculate the consecutive candle.

        Returns
        -------
        series : pd.Series
            The consecutive candle signal.
        '''
        cons_up = (self.cdl_body >= pct * self.cdl_range)\
                & (self.cdl_body.shift() >= pct * self.cdl_range.shift())\
                & (self.cdl_body.shift(2) >= pct * self.cdl_range.shift(2))\
                & (self.cdl_body > self.cdl_body.shift(3))\
                & (self.cdl_body.shift() > self.cdl_body.shift(3))\
                & (self.cdl_body.shift(2) > self.cdl_body.shift(3))\
                & (self.cdl_move == 1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == 1)
        cons_down = (self.cdl_body >= pct * self.cdl_range)\
                & (self.cdl_body.shift() >= pct * self.cdl_range.shift())\
                & (self.cdl_body.shift(2) >= pct * self.cdl_range.shift(2))\
                & (self.cdl_body > self.cdl_body.shift(3))\
                & (self.cdl_body.shift() > self.cdl_body.shift(3))\
                & (self.cdl_body.shift(2) > self.cdl_body.shift(3))\
                & (self.cdl_move == -1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == -1)

        series = pd.Series('', index=self.df.index)
        series.loc[cons_up] = 'white_soldiers'
        series.loc[cons_down] = 'black_crows'
        series.name = 'CDL_CONS'
        return series

    def CDL_LINESTR(self) -> pd.Series:
        '''
        Line Strike Candle

        Returns
        -------
        series : pd.Series
            The line strike candle signal.
        '''
        strike_body = self.cdl_body.shift() + self.cdl_body.shift(2) + self.cdl_body.shift(3)
        line_strike_up = (self.cdl_body >= strike_body) & (self.cdl_move == 1)\
                        & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == -1) & (self.cdl_move.shift(3) == -1)
        line_strike_down = (self.cdl_body >= strike_body) & (self.cdl_move == -1)\
                        & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == 1) & (self.cdl_move.shift(3) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[line_strike_up] = 'line_strike_bull'
        series.loc[line_strike_down] = 'line_strike_bear'
        series.name = 'CDL_LINESTR'
        return series

    def CDL_3RISING(self) -> pd.Series:
        '''
        Rising Three Candle

        Returns
        -------
        series : pd.Series
            The rising three candle signal.
        '''
        rising_body = self.cdl_body.shift() + self.cdl_body.shift(2) + self.cdl_body.shift(3)
        rising_three = (self.cdl_body >= rising_body) & (self.cdl_body.shift(4) >= rising_body)\
                        & (self.cdl_move == 1) & (self.cdl_move.shift(4) == 1)\
                        & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == -1) & (self.cdl_move.shift(3) == -1)

        series = pd.Series('', index=self.df.index)
        series.loc[rising_three] = 'rising_three'
        series.name = 'CDL_3RISING'
        return series

    def CDL_3FALLING(self) -> pd.Series:
        '''
        Falling Three Candle

        Returns
        -------
        series : pd.Series
            The falling three candle signal.
        '''
        falling_body = self.cdl_body.shift() + self.cdl_body.shift(2) + self.cdl_body.shift(3)
        falling_three = (self.cdl_body > falling_body) & (self.cdl_body.shift(4) > falling_body)\
                        & (self.cdl_move == -1) & (self.cdl_move.shift(4) == -1)\
                        & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == 1) & (self.cdl_move.shift(3) == 1)

        series = pd.Series('', index=self.df.index)
        series.loc[falling_three] = 'falling_three'
        series.name = 'CDL_3FALLING'
        return series

    def CDL_HIKKAKE(self) -> pd.Series:
        '''
        Hikkake Candle

        Returns
        -------
        series : pd.Series
            The hikkake candle signal.
        '''
        hikkake_up = (self.cdl_body > 1.5 * self.cdl_body.shift())\
                    & (self.cdl_body > 1.5 * self.cdl_body.shift(3))\
                    & (self.cdl_body.shift(2) > 1.5 * self.cdl_body.shift())\
                    & (self.cdl_body.shift(2) > 1.5 * self.cdl_body.shift(3))\
                    & (self.df['Close'] > self.df['High'].shift(3))\
                    & (self.cdl_move == 1) & (self.cdl_move.shift() == -1) & (self.cdl_move.shift(2) == -1) & (self.cdl_move.shift(3) == 1)
        hikkake_down = (self.cdl_body > 1.5 * self.cdl_body.shift())\
                    & (self.cdl_body > 1.5 * self.cdl_body.shift(3))\
                    & (self.cdl_body.shift(2) > 1.5 * self.cdl_body.shift())\
                    & (self.cdl_body.shift(2) > 1.5 * self.cdl_body.shift(3))\
                    & (self.df['Close'] < self.df['Low'].shift(3))\
                    & (self.cdl_move == -1) & (self.cdl_move.shift() == 1) & (self.cdl_move.shift(2) == 1) & (self.cdl_move.shift(3) == -1)

        series = pd.Series('', index=self.df.index)
        series.loc[hikkake_up] = 'hikkake_bull'
        series.loc[hikkake_down] = 'hikkake_bear'
        series.name = 'CDL_HIKKAKE'
        return series

    def CDL_FVG(self) -> pd.DataFrame:
        '''
        Fair Value Gaps

        Returns
        -------
        pd.DataFrame
            DataFrame with fvg_upper, fvg_lower, fvg_side, fvg_breakaway columns.
        '''
        condition1 = (self.df['High'].shift(1) < self.df['Low'].shift(-1))\
                    & (self.df['High'].shift(1) > self.df['Open'])\
                    & (self.df['Low'].shift(-1) < self.df['Close'])
        condition2 = (self.df['Low'].shift(1) > self.df['High'].shift(-1))\
                    & (self.df['Low'].shift(1) < self.df['Open'])\
                    & (self.df['High'].shift(-1) > self.df['Close'])
        condition_breakaway = (condition1 & (self.df['High'] < self.df['Close'].shift(-1)))\
                            | (condition2 & (self.df['Low'] > self.df['Close'].shift(-1)))

        fvg_upper = pd.Series(-1.0, index=self.df.index, name='fvg_upper')
        fvg_upper.loc[condition1] = self.df['Low'].shift(-1).loc[condition1]
        fvg_upper.loc[condition2] = self.df['Low'].shift(1).loc[condition2]

        fvg_lower = pd.Series(-1.0, index=self.df.index, name='fvg_lower')
        fvg_lower.loc[condition1] = self.df['High'].shift(1).loc[condition1]
        fvg_lower.loc[condition2] = self.df['High'].shift(-1).loc[condition2]

        fvg_side = pd.Series(0, index=self.df.index, name='fvg_side')
        fvg_side.loc[condition1] = 1
        fvg_side.loc[condition2] = -1

        fvg_breakaway = pd.Series(0, index=self.df.index, name='fvg_breakaway')
        fvg_breakaway.loc[condition_breakaway] = 1

        dataframe = pd.concat([fvg_upper, fvg_lower, fvg_side, fvg_breakaway], axis=1)
        return dataframe

    def CDL_ORDINAL(self, d: int = 10, drift: int = 1, min_pct: float = 0.001) -> pd.Series:
        '''
        Ordinal Patterns

        Parameters
        ----------
        d : int
            The period of the ordinal patterns.
        drift : int
            The period of return.
        min_pct : float
            The minimum percentage return for the ordinal patterns.

        Returns
        -------
        series : pd.Series
            The ordinal patterns.
        '''
        assert(d > 0)
        df_diff = pd.DataFrame(index=self._index)
        df_diff['ReturnSign'] = self._close.pct_change(drift).fillna(0).apply(lambda x: 1 if x > min_pct else (-1 if x < -min_pct else 0))
        for i in range(1, d + 1):
            df_diff[f'ReturnSign_lag{i}'] = df_diff[f'ReturnSign'].shift(i).fillna(0).astype('int')
        series = df_diff.astype('str').apply(lambda x: ','.join(x), axis=1)
        series.iloc[:d-1] = np.nan
        series.name = f'CDL_ORDINAL_{d}'
        series = series.astype('category')
        return series

    def CDL_ORDINAL_AMPLITUDE(self, d: int = 5, max_pct: float = 0.2, pct_step: float = 1.0, sign: bool = False) -> pd.Series:
        '''
        Ordinal Patterns Amplitude

        Parameters
        ----------
        d : int
            The period of the ordinal patterns.
        max_pct : float
            The maximum percentage return for the ordinal patterns.
        pct_step : float
            The percentage step for the ordinal patterns.
        sign : bool
            If True, the ordinal patterns will be signed.

        Returns
        -------
        series : pd.Series
            The ordinal patterns amplitude.
        '''
        assert(d > 0 and max_pct >= 0.03 and pct_step >= 0.1)
        max_pct = (max_pct * 100) + 1e-5
        df_retcat = pd.DataFrame(index=self._index)
        df_retcat['Return_Cat'] = self._close.pct_change().dropna()\
                                .apply(lambda x: round(x*100,1) if pct_step % 1 > 0 else round(x*100))\
                                .apply(lambda x: max_pct-pct_step if x >= max_pct else x)
        if pct_step % 1 > 0:
            df_retcat['Return_Cat'] = df_retcat['Return_Cat'].apply(lambda x: np.floor(x) if x < np.floor(x)+pct_step else np.floor(x)+pct_step)

        if sign:
            df_retcat['Return_Cat'] = df_retcat['Return_Cat'] * self._close.pct_change().dropna().apply(np.sign)

        for i in range(1, d):
            df_retcat[f'Return_Cat_lag{i}'] = df_retcat[f'Return_Cat'].shift(i).fillna(0).astype('float')

        series = df_retcat.astype('str').apply(lambda x: ','.join(x), axis=1)
        series.iloc[:d-1] = np.nan
        series.name = f'CDL_ORDINAL_AMPLITUDE_{d}'
        series = series.astype('category')
        return series
