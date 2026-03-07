# Coding Style

## Shell and Command Running Guidelines

When running any command related to this project, always use the Windows Command Prompt (CMD), not a terminal inside VSCode or other shells.

- **Virtual Environment**: This project uses [uv](https://github.com/astral-sh/uv) as the package manager.
- **Activation**: Always initialize the virtual environment before running any script:
    ```
    source .venv/Scripts/activate
    ```
- **Running scripts**: Use `uv` for script invocation. Instead of `python path/to/script.py`, use:
    ```
    uv run path/to/script.py
    ```
- Always run commands in the following order:
    1. Open CMD.
    2. Run `source .venv/Scripts/activate`.
    3. Run your desired script with `uv run ...`.

## Naming Conventions
- **Variables**: snake_case (`entry_price`, `in_market`)
- **Constants**: UPPER_SNAKE_CASE (`MAX_RETRIES`)
- **Classes**: PascalCase (`StrategyVectBase`, `AssetsLoader`)
- **Methods/Functions**: snake_case (`get_signals`, `on_start`)
- **Private methods**: single underscore prefix (`_get_trades`, `_calculate_exits`)
- **DataFrame columns**: PascalCase (`EntryTime`, `ExitPrice`, `Close`, `ReturnPct`)
- **kwargs keys**: snake_case (`period_fast`, `market_side`)

## Formatting
- **Indentation**: 4 spaces
- **Max line length**: [e.g. 100 / 120 characters — pick one]
- **Blank lines**: 1 between methods inside a class, 1 between top-level definitions
- **Import ordering**: stdlib → third-party (pandas, numpy) → local (backtester.*), separated by blank lines
- **Trailing commas**: no
- **Quotes**: [single / double — you use single in most places, confirm?]
- **Multiline function/method signatures**:  
  - If a function/method has multiple parameters, place each parameter on its own line,  
    with the opening parenthesis on the same line as the function name.  
    All parameter lines should align horizontally with the text below the function/method (PEP8 "hanging indent" style).  
    For example:
    ```python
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
    ```
  - *Do NOT* use the style where parameters are aligned directly under the opening parenthesis.
    The following is NOT allowed:
    ```python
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
    ```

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
- **Docstring paragraph style**: Write text in docstrings so that each logical section (e.g. short summary, Parameters, Returns, each Args/Returns entry) remains on its own single line and does not wrap to the next line.  
  *Do NOT break lines in the middle of paragraphs or sentences to create jagged "manual" line breaks as in:*
    ```
    Logic
    -----
    Entry  : Fast EMA crosses above (long) / below (short) Slow EMA
             AND ADX > adx_threshold  (confirming a trending market)
    Exit   : Opposite EMA crossover  OR  ADX drops below adx_threshold
             (market became choppy — exit quickly to avoid whipsaw losses)
    ```
    *Instead, write as:*
    ```
    Logic
    -----
    Entry: Fast EMA crosses above (long)/below (short) Slow EMA
    AND ADX > adx_threshold (confirming a trending market)
    Exit: Opposite EMA crossover OR ADX drops below adx_threshold
    (market became choppy — exit quickly to avoid whipsaw losses)
    ```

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
