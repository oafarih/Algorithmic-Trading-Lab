import pandas as pd
import numpy as np
from typing import Tuple

class TrendLine:
    """Rolling support and resistance trend lines fitted over OHLC data using pivot-based slope optimization."""

    def __init__(self, data: pd.DataFrame, lookback: int, fit_type: str = "close") -> None:
        """
        Parameters
        ----------
        data : pd.DataFrame
            Must contain at least 'Close'. If fit_type is 'high_low', must also have 'High' and 'Low'.
        lookback : int
            Rolling window size for fitting trend lines.
        fit_type : str, optional
            'close' to fit on close only, or 'high_low' to use high/low for resistance/support.

        Raises
        ------
        ValueError
            If fit_type is not 'close' or 'high_low'.

        Returns
        -------
        None
        """
        self.lookback = lookback
        if fit_type not in ["close", "high_low"]:
            raise ValueError("fit_type must be 'close' or 'high_low'")
        self.fit_type = fit_type

        self._close = data['Close']
        self._high = data['High']
        self._low = data['Low']

    def _check_trend_line(self, support: bool, pivot: int, slope: float, price: np.ndarray) -> float:
        """
        Sum of squared errors of the line vs price, or -1 if the line crosses the data (invalid).
        Support line must lie on or below all points; resistance line on or above.

        Parameters
        ----------
        support : bool
            True for support line (must not go above data), False for resistance (must not go below).
        pivot : int
            Index in price through which the line passes.
        slope : float
            Slope of the line.
        price : np.ndarray
            Price (or level) series to fit against.

        Returns
        -------
        float
            Sum of squared errors, or -1.0 if the line is invalid (crosses the data).
        """
        intercept = -slope * pivot + price[pivot]
        line_vals = slope * np.arange(len(price)) + intercept
        diffs = line_vals - price
        if support and diffs.max() > 1e-5:
            return -1.0
        elif not support and diffs.min() < -1e-5:
            return -1.0
        err = (diffs ** 2.0).sum()
        return err

    def _optimize_slope(self, support: bool, pivot: int, slope: float, price: np.ndarray) -> Tuple[float, float]:
        """
        Find slope that minimizes SSE while keeping the line valid (no cross). Line passes through (pivot, price[pivot]).

        Parameters
        ----------
        support : bool
            True for support line, False for resistance.
        pivot : int
            Index in price through which the line must pass.
        slope : float
            Initial slope for the search.
        price : np.ndarray
            Price (or level) series.

        Returns
        -------
        tuple of (float, float)
            (slope, intercept) of the best valid line.
        """
        slope_unit = (price.max() - price.min()) / len(price) if len(price) > 0 else 1.0
        opt_step = 1.0
        min_step = 0.0001
        curr_step = opt_step
        best_slope = slope
        best_err = self._check_trend_line(support, pivot, slope, price)
        assert(best_err >= 0.0)
        get_derivative = True
        derivative = None

        while curr_step > min_step:
            if get_derivative:
                slope_change = best_slope + slope_unit * min_step
                test_err = self._check_trend_line(support, pivot, slope_change, price)
                derivative = test_err - best_err
                if test_err < 0.0:
                    slope_change = best_slope - slope_unit * min_step
                    test_err = self._check_trend_line(support, pivot, slope_change, price)
                    derivative = best_err - test_err
                if test_err < 0.0:
                    raise Exception("Derivative failed. Check your data.")
                get_derivative = False

            if derivative > 0.0:
                test_slope = best_slope - slope_unit * curr_step
            else:
                test_slope = best_slope + slope_unit * curr_step

            test_err = self._check_trend_line(support, pivot, test_slope, price)
            if test_err < 0 or test_err >= best_err:
                curr_step *= 0.5
            else:
                best_err = test_err
                best_slope = test_slope
                get_derivative = True
        return (best_slope, -best_slope * pivot + price[pivot])

    def _fit_trendlines_close(self, range_start: int, range_end: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Fit support and resistance trend lines using 'Close' prices over the specified window.

        Parameters
        ----------
        range_start : int
            Start index of the window within self._close for fitting.
        range_end : int
            End index of the window within self._close for fitting.

        Returns
        -------
        tuple of (tuple, tuple)
            (support_coefs, resist_coefs), each as (slope, intercept).
        """
        _close_rng = self._close.iloc[range_start:range_end].values

        x = np.arange(len(_close_rng))
        coefs = np.polyfit(x, _close_rng, 1)
        line_points = coefs[0] * x + coefs[1]
        upper_pivot = (_close_rng - line_points).argmax()
        lower_pivot = (_close_rng - line_points).argmin()
        support_coefs = self._optimize_slope(True, lower_pivot, coefs[0], _close_rng)
        resist_coefs = self._optimize_slope(False, upper_pivot, coefs[0], _close_rng)
        return (support_coefs, resist_coefs)

    def _fit_trendlines_high_low(self, range_start: int, range_end: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Fit support and resistance trend lines using 'Low' for support and 'High' for resistance,
        with pivots determined from a regression over the 'Close' prices within the given window.

        Parameters
        ----------
        range_start : int
            Start index of the window for fitting.
        range_end : int
            End index of the window for fitting.

        Returns
        -------
        tuple of (tuple, tuple)
            (support_coefs, resist_coefs), each as (slope, intercept).
        """
        _close_rng = self._close.iloc[range_start:range_end].values
        _high_rng = self._high.iloc[range_start:range_end].values
        _low_rng = self._low.iloc[range_start:range_end].values

        x = np.arange(len(_close_rng))
        coefs = np.polyfit(x, _close_rng, 1)
        line_points = coefs[0] * x + coefs[1]
        upper_pivot = (_high_rng - line_points).argmax()
        lower_pivot = (_low_rng - line_points).argmin()
        support_coefs = self._optimize_slope(True, lower_pivot, coefs[0], _low_rng)
        resist_coefs = self._optimize_slope(False, upper_pivot, coefs[0], _high_rng)
        return (support_coefs, resist_coefs)
    
    def fit(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute rolling support and resistance trend line values for each bar.

        Returns
        -------
        df_slope : pd.DataFrame
            Columns 'support_slope' and 'resist_slope', index aligned to self._close.
        df_fit : pd.DataFrame
            Columns 'support_line' and 'resist_line' (line value at the current bar of each window).
        """
        idx = self._close.index
        n = len(self._close)
        support_slope = [np.nan] * n
        resist_slope = [np.nan] * n

        support_fit = [np.nan] * n
        resist_fit = [np.nan] * n
        
        for i in range(self.lookback - 1, n):
            range_start = i - self.lookback + 1
            range_end = i + 1
            if self.fit_type == "close":
                coefs = self._fit_trendlines_close(range_start, range_end)
            else:
                coefs = self._fit_trendlines_high_low(range_start, range_end)

            s_slope, s_intercept = coefs[0]
            r_slope, r_intercept = coefs[1]

            support_slope[i] = s_slope
            resist_slope[i] = r_slope

            support_fit[i] = s_slope * (self.lookback - 1) + s_intercept
            resist_fit[i] = r_slope * (self.lookback - 1) + r_intercept

        df_slope = pd.DataFrame({
            "support_slope": support_slope,
            "resist_slope": resist_slope
        }, index=idx)

        df_fit = pd.DataFrame({
            "support_line": support_fit,
            "resist_line": resist_fit
        }, index=idx)

        return df_slope, df_fit
