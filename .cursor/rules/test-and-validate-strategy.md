# Test and Validate Strategy

This step runs **after** [vectorized-strategy-developpement.md](vectorized-strategy-developpement.md). Once a vectorized strategy is implemented, test and validate it as below before considering it approved.

---

## 1. Test scope

- **Assets and market:**:
  - `('BTC', 'crypto'), ('ETH', 'crypto'), ('XRP', 'crypto'), ('SOL', 'crypto')`
- **Timeframes:**:
  - `('hour', 1)`

Run the test pipeline for each `(asset, market)` and each `(timeframe, freq)` combination (or a representative subset when doing a quick check).

---

## 2. Test pipeline (per asset and timeframe)

For each asset and timeframe, follow this flow (example: ETH, 1h).

### 2.1 Load data

```python
from lab.data.loader import AssetsLoader

asset, market, fill_bars = 'ETH', 'crypto', True
timeframe, freq = 'hour', 1

data = AssetsLoader(
    asset=asset, market=market, fill_bars=fill_bars
).time_bars(
    timeframe=timeframe,
    freq=freq
)
```

### 2.2 Resolve strategy and optimizer/split config

```python
from lab.strategy.strategies import STRATEGY_REGISTRY

strategy_name = 'YourStrategyName'
info = STRATEGY_REGISTRY[strategy_name]
strategy_class = info['class']
strategy_kwargs = info['strategy_kwargs']
optimizer_kwargs = {'n_trials': 1000, 'n_jobs': 32, 'show_progress_bar': True, 'pruner': 'median'}
split_kwargs = {'tf': 'year', 'n_train': 3, 'n_test': 1, 'anchored': False}
```

### 2.3 Optimize and run backtest

```python
from lab.engine.asset import AssetTest

bt = AssetTest(strategy=strategy_class)
opt_kwargs, trials_df = bt.bt_strategy_optimize(
    data=data,
    objective='Returns_MaxDrawdown',
    optimizer='tpe_pruning',
    strategy_kwargs=strategy_kwargs,
    optimizer_kwargs=optimizer_kwargs
)
trades, stats, evolution = bt.bt_strategy_run(data=data, **opt_kwargs)
```

---

## 3. Validation criteria

Using the `stats` returned by `bt_strategy_run`, the strategy is **validated** only if both conditions hold:

1. **Returns:** `stats['Returns'] > stats['Returns BnH']` — strategy total return beats buy-and-hold.
2. **Max Drawdown:** `stats['Max Drawdown'] > stats['Max Drawdown BnH']` — strategy drawdown is less severe than buy-and-hold (e.g. -0.2 > -0.5 means the strategy is better).

If either condition fails for a given (asset, timeframe), the strategy is not validated for that configuration; document the result and iterate (e.g. adjust logic or parameters) before re-running the test.

---

## 4. Summary

- Test on all `assets_market` and `timeframe_freq`.
- For each run: load data → get strategy from `STRATEGY_REGISTRY` → optimize with `bt_strategy_optimize` → run with `bt_strategy_run(**opt_kwargs)`.
- Validate with: **Returns > Returns BnH** and **Max Drawdown > Max Drawdown BnH** in `stats`.
