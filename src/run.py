import os
from pathlib import Path
from joblib import Parallel, delayed

from lab.strategy.blueprint import StrategyVectBase
from lab.data.loader import AssetsLoader
from lab.engine.asset import AssetTest
from lab.strategy.strategies import STRATEGY_REGISTRY

RESULTS_DIR = Path(__file__).resolve().parents[1] / 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_strategy(
        strategy: StrategyVectBase,
        name: str,
        asset: str,
        market: str,
        timeframe: str,
        freq: int,
        objective: str,
        optimizer: str,
        ft_mode: str,
        strategy_kwargs: dict,
        optimizer_kwargs: dict,
        split_kwargs: dict
    ) -> None:

    STRATEGY_DIR = os.path.join(RESULTS_DIR, name, f'{freq}{timeframe}', asset)
    os.makedirs(STRATEGY_DIR, exist_ok=True)

    data = AssetsLoader(
        asset=asset, market=market, fill_bars=True
    ).time_bars(
        timeframe=timeframe, freq=freq
    )

    test = AssetTest(strategy=strategy)

    opt_kwargs, trials = test.bt_strategy_optimize(
        data=data,
        objective=objective,
        optimizer=optimizer,
        strategy_kwargs=strategy_kwargs,
        optimizer_kwargs=optimizer_kwargs
    )
    trades, stats, evolution = test.bt_strategy_run(
        data=data,
        **opt_kwargs
    )

    BACKTEST_DIR = os.path.join(STRATEGY_DIR, 'back_test')
    os.makedirs(BACKTEST_DIR, exist_ok=True)

    trades.to_csv(os.path.join(BACKTEST_DIR, 'trades.csv'), index=False)
    evolution.to_csv(os.path.join(BACKTEST_DIR, 'evolution.csv'), index=False)
    stats.to_csv(os.path.join(BACKTEST_DIR, 'stats.csv'), index=True)
    trials.to_csv(os.path.join(BACKTEST_DIR, 'trials.csv'), index=False)

    def update_strategy_kwargs(trials, st_kwargs, q):
        best_trials = trials.loc[
            trials['value'] >= trials['value'].quantile(q)
        ]
        if (best_trials.empty) | (best_trials['value'].max() == float('-inf')):
            return st_kwargs
        best_space = st_kwargs.copy()
        for p in best_space.keys():
            col_min = best_trials[p].min()
            col_max = best_trials[p].max()
            if best_space[p]['type'] == 'int':
                col_min = int(col_min)
                col_max = int(col_max)
            else:
                col_min = float(col_min)
                col_max = float(col_max)
            best_space[p]['low'] = col_min
            best_space[p]['high'] = col_max
        return best_space

    new_strategy_kwargs = update_strategy_kwargs(trials=trials, st_kwargs=strategy_kwargs, q=0.9)

    trades, stats, evolution, ft_stats, opt_kwargs = test.ft_optimize(
        data=data,
        mode=ft_mode,
        objective=objective,
        optimizer=optimizer,
        strategy_kwargs=new_strategy_kwargs,
        optimizer_kwargs=optimizer_kwargs,
        split_kwargs=split_kwargs
    )

    FORWARDTEST_DIR = os.path.join(STRATEGY_DIR, 'forward_test')
    os.makedirs(FORWARDTEST_DIR, exist_ok=True)

    trades.to_csv(os.path.join(FORWARDTEST_DIR, 'trades.csv'), index=False)
    evolution.to_csv(os.path.join(FORWARDTEST_DIR, 'evolution.csv'), index=False)
    stats.to_csv(os.path.join(FORWARDTEST_DIR, 'stats.csv'), index=True)
    ft_stats.to_csv(os.path.join(FORWARDTEST_DIR, 'ft_stats.csv'), index=False)

def main(name: str, asset: str, market: str, timeframe: str, freq: int) -> None:
    
    st_kwargs = STRATEGY_REGISTRY[name]
    run_kwargs = {
        'strategy': st_kwargs['class'],
        'name': name,
        'asset': asset,
        'market': market,
        'timeframe': timeframe,
        'freq': freq,
        'objective': 'Sharpe_AvgDrawdown_nTrades',
        'optimizer': 'tpe_pruning',
        'ft_mode': 'continuous',
        'strategy_kwargs': st_kwargs['strategy_kwargs'],
        'optimizer_kwargs': {
            'n_trials': 1000,
            'n_jobs': 1,
            'show_progress_bar': True,
            'pruner': 'median'
        },
        'split_kwargs': {
            'tf': 'month',
            'n_train': 12,
            'n_test': 1,
            'anchored': True
        }
    }
    run_strategy(**run_kwargs)

if __name__ == '__main__':

    strategies = list(STRATEGY_REGISTRY.keys())
    assets_market = [
        ('BTC', 'crypto'), ('ETH', 'crypto'), ('XRP', 'crypto'), ('SOL', 'crypto'),
        ('LINK', 'crypto'), ('HBAR', 'crypto'), ('UNI', 'crypto'), ('DOT', 'crypto'),
        ('FET', 'crypto'), ('ALGO', 'crypto'), ('DOGE', 'crypto'), ('AVAX', 'crypto'),
        ('FIL', 'crypto'), ('RENDER', 'crypto'), ('OP', 'crypto'), ('SUI', 'crypto')
    ]
    timeframe_freq = [
        ('hour', 1), ('hour', 4)
    ]
    jobs = [
        (strategy, asset, market, timeframe, freq)
        for strategy in strategies
        for asset, market in assets_market
        for timeframe, freq in timeframe_freq
    ]
    Parallel(n_jobs=32, backend='loky')(
        delayed(main)(strategy, asset, market, timeframe, freq)
        for strategy, asset, market, timeframe, freq in jobs
    )

            