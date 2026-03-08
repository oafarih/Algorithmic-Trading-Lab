from typing import Any, List, Dict, Tuple, Type, Union, Optional

import pandas as pd
import numpy as np
import optuna
from optuna.samplers import (
    TPESampler,
    CmaEsSampler,
    QMCSampler,
    GridSampler,
    RandomSampler,
    BruteForceSampler
)
from optuna.pruners import (
    MedianPruner,
    SuccessiveHalvingPruner,
    HyperbandPruner,
    ThresholdPruner,
    PercentilePruner
)
optuna.logging.set_verbosity(optuna.logging.CRITICAL)

from lab.engine.statistics import TradeStatistics
from lab.strategy.blueprint import StrategyBase, StrategyVectBase

class OptimizationModels:
    """Parameter optimization for strategies (e.g. genetic algorithm)."""

    def __init__(self, strategy: Type[Union[StrategyBase, StrategyVectBase]], **kwargs: Any) -> None:
        """
        Initialize the optimizer with a strategy class and default parameter names/bounds.

        Parameters
        ----------
        strategy : Type[Union[StrategyBase, StrategyVectBase]]
            Strategy class to optimize (e.g. SwingStrategyVect).
        **kwargs : Any
            Keyword arguments defining parameter names and search space.
            
            For Optuna, each kwarg should be a dict with keys:
            - 'type': 'int', 'float', or 'categorical'
            - 'low': minimum value (for int/float)
            - 'high': maximum value (for int/float)
            - 'choices': list of choices (for categorical)
            - 'log': bool, whether to use log scale (optional, for float)
            - 'step': step size (optional, for int/float)
        """
        self.st = strategy
        self.st_kwargs = kwargs
        self._validate_search_space()
    
    def _validate_search_space(self) -> None:
        """Validate that search space is properly formatted for Optuna."""
        for param_name, param_config in self.st_kwargs.items():
            if not isinstance(param_config, dict):
                raise ValueError(
                    f"Parameter '{param_name}' must be a dict with 'type' key. "
                    f"Example: {{'type': 'int', 'low': 1, 'high': 100}}"
                )
            if 'type' not in param_config:
                raise ValueError(f"Parameter '{param_name}' must have 'type' key.")

    def _get_trials_df(self, study: optuna.Study) -> pd.DataFrame:
        """
        Extract a clean DataFrame of all trial results from an Optuna study.

        Parameters
        ----------
        study : optuna.Study
            Completed Optuna study.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: trial number, objective value(s),
            and each parameter. Sorted by objective value descending.
        """
        records = []
        for trial in study.trials:
            row = {}
            if trial.values is not None and len(trial.values) > 1:
                for i, v in enumerate(trial.values):
                    row[f'value_{i}'] = v
            else:
                row['value'] = trial.value
            row.update(trial.params)
            records.append(row)

        df = pd.DataFrame(records).drop_duplicates().reset_index(drop=True)
        sort_col = 'value' if 'value' in df.columns else 'value_0'
        return df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    def fn_objective(self, stats: pd.Series, objective: str) -> float:
        """Calculate the objective value based on the provided statistics and objective type.
        Returns -np.inf when stats are empty or value is invalid so Optuna marks the trial as complete.
        """
        if stats.empty:
            return float('-inf')

        if objective in stats.index:
            val = stats[objective]
            return val if isinstance(val, (int, float)) and np.isfinite(val) else float('-inf')

        obj_stats = stats.copy()
        value = None

        if objective == 'Returns_MaxDrawdown':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01

            value = obj_stats['Returns'] / (1 + obj_stats['Max Drawdown'])

        elif objective == 'ProfitFactor_MaxDrawdown':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Avg Profit Factor'] < 1:
                obj_stats['Avg Profit Factor'] = 0
            elif obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01

            value = (
                obj_stats['Avg Profit Factor']
                * np.sqrt(obj_stats['Number Of Trades'])
                / (1 + obj_stats['Max Drawdown'])
            )
        
        elif objective == 'Expectancy_AvgDrawdown_nTrades':

            obj_stats['Avg Drawdown'] = np.abs(obj_stats['Avg Drawdown'])

            if obj_stats['Avg Drawdown'] < 0.01:
                obj_stats['Avg Drawdown'] = 0.01

            value = (
                (1 + obj_stats['Expectancy'])
                * np.sqrt(obj_stats['Number Of Trades'])
                / (1 + obj_stats['Avg Drawdown'])
            )
        
        elif objective == 'Expectancy_MaxDrawdown_nTrades':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])
            
            if obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01
            
            value = (
                (1 + obj_stats['Expectancy'])
                * np.sqrt(obj_stats['Number Of Trades'])
                / (1 + obj_stats['Max Drawdown'])
            )

        elif objective == 'Sharpe_AvgDrawdown_nTrades':

            obj_stats['Avg Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Avg Drawdown'] < 0.01:
                obj_stats['Avg Drawdown'] = 0.01

            value = (
                obj_stats['Sharpe Ratio']
                * np.sqrt(obj_stats['Number Of Trades'])
                / (1 + obj_stats['Avg Drawdown'])
            )

        elif objective == 'Calmar_AvgDrawdown_nTrades':
            
            obj_stats['Avg Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Avg Drawdown'] < 0.01:
                obj_stats['Avg Drawdown'] = 0.01

            value = (
                obj_stats['Calmar Ratio']
                * np.sqrt(obj_stats['Number Of Trades'])
                / (1 + obj_stats['Avg Drawdown'])
            )

        elif objective == 'Sortino_AvgDrawdown_nTrades':

            obj_stats['Avg Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Avg Drawdown'] < 0.01:
                obj_stats['Avg Drawdown'] = 0.01

            value = (
                obj_stats['Sortino Ratio']
                * np.sqrt(obj_stats['Number Of Trades'])
                / (1 + obj_stats['Avg Drawdown'])
            )
        
        elif objective == 'Returns_Volatility':

            value = obj_stats['Annualized Returns'] / obj_stats['Annualized Volatility']

        if isinstance(value, (int, float)) and np.isfinite(value):
            return value
        return float('-inf')

    def _create_objective(self, data: pd.DataFrame, objective: str):
        """
        Create Optuna objective function.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.

        Returns
        -------
        callable
            Objective function for Optuna.
        """
        def objective_func(trial: optuna.Trial) -> float:
            solution_kwargs = {}
            
            for param_name, param_config in self.st_kwargs.items():
                param_type = param_config['type']
                
                if param_type == 'int':
                    solution_kwargs[param_name] = trial.suggest_int(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        step=param_config.get('step', 1)
                    )
                
                elif param_type == 'float':
                    solution_kwargs[param_name] = trial.suggest_float(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        log=param_config.get('log', False),
                        step=param_config.get('step', None)
                    )
                
                elif param_type == 'categorical':
                    solution_kwargs[param_name] = trial.suggest_categorical(
                        param_name,
                        param_config['choices']
                    )
            
            stats = self._strategy_run(data, **solution_kwargs)
            
            return self.fn_objective(stats, objective)
        
        return objective_func

    def opt_tpe(
            self,
            data: pd.DataFrame,
            objective: str,
            n_trials: int = 100,
            n_jobs: int = 1,
            timeout: Optional[float] = None,
            show_progress_bar: bool = True,
            **sampler_kwargs: Any
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Tree-structured Parzen Estimator (TPE) optimization.
        
        **Best for:** General-purpose optimization, most recommended.
        **Speed:** Fast, intelligent sampling.
        **Sample Efficiency:** Excellent (10-50x better than random/GA).

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs (use -1 for all cores, or specify like 32).
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        **sampler_kwargs
            Additional arguments for TPESampler (e.g., n_startup_trials).

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        sampler = TPESampler(**sampler_kwargs)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )
        
        return study.best_params, self._get_trials_df(study)

    def opt_cmaes(
            self,
            data: pd.DataFrame,
            objective: str,
            n_trials: int = 100,
            n_jobs: int = 1,
            timeout: Optional[float] = None,
            show_progress_bar: bool = True,
            **sampler_kwargs: Any
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Covariance Matrix Adaptation Evolution Strategy (CMA-ES).
        
        **Best for:** Continuous parameter optimization.
        **Speed:** Medium, adapts to fitness landscape.
        **Sample Efficiency:** Good for continuous spaces.
        **Note:** Works best with continuous (float) parameters only.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs.
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        **sampler_kwargs
            Additional arguments for CmaEsSampler.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        sampler = CmaEsSampler(**sampler_kwargs)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )
        
        return study.best_params, self._get_trials_df(study)

    def opt_qmc(
            self,
            data: pd.DataFrame,
            objective: str,
            n_trials: int = 100,
            n_jobs: int = 1,
            timeout: Optional[float] = None,
            show_progress_bar: bool = True,
            **sampler_kwargs: Any
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Quasi-Monte Carlo (QMC) Sampler.
        
        **Best for:** Better coverage than random sampling, good for exploration.
        **Speed:** Fast, deterministic.
        **Sample Efficiency:** Better than random, worse than TPE.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs.
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        **sampler_kwargs
            Additional arguments for QMCSampler.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        sampler = QMCSampler(**sampler_kwargs)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )
        
        return study.best_params, self._get_trials_df(study)

    def opt_grid(
            self,
            data: pd.DataFrame,
            objective: str,
            grid_values: Optional[Dict[str, List]] = None,
            n_jobs: int = 1,
            show_progress_bar: bool = True
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Grid Search - exhaustively tests all combinations.
        
        **Best for:** Small search spaces, reproducible results, when you want to test specific values.
        **Speed:** Slow - tests ALL combinations.
        **Sample Efficiency:** N/A - tests everything.
        **Warning:** Combinatorial explosion - use sparingly!
        
        Example: 3 params with 10 values each = 10³ = 1000 trials.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        grid_values : Dict[str, List], optional
            Specific values to test for each parameter.
            If None, uses default grid based on search space definition.
            Example: {'sma_fast': [10, 20, 30], 'sma_slow': [50, 100, 150]}
        n_jobs : int
            Number of parallel jobs.
        show_progress_bar : bool
            Show optimization progress.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        if grid_values is None:
            grid_values = {}
            for param_name, param_config in self.st_kwargs.items():
                param_type = param_config['type']
                
                if param_type == 'int':
                    low, high = param_config['low'], param_config['high']
                    step = max(1, (high - low) // 10)
                    grid_values[param_name] = list(range(low, high + 1, step))
                
                elif param_type == 'float':
                    low, high = param_config['low'], param_config['high']
                    if param_config.get('log', False):
                        grid_values[param_name] = list(np.logspace(
                            np.log10(low), np.log10(high), num=10
                        ))
                    else:
                        grid_values[param_name] = list(np.linspace(low, high, num=10))
                
                elif param_type == 'categorical':
                    grid_values[param_name] = param_config['choices']
        
        total_trials = np.prod([len(values) for values in grid_values.values()])
        
        sampler = GridSampler(grid_values)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=int(total_trials),
            n_jobs=n_jobs,
            show_progress_bar=show_progress_bar
        )
        
        return study.best_params, self._get_trials_df(study)

    def opt_bruteforce(
            self,
            data: pd.DataFrame,
            objective: str,
            n_jobs: int = 1,
            show_progress_bar: bool = True
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Brute Force Search - tests ALL possible combinations (for discrete parameters).
        
        **Best for:** Very small search spaces with discrete parameters only.
        **Speed:** Very slow - literally tries everything.
        **Sample Efficiency:** N/A - exhaustive search.
        **Warning:** ONLY use with small discrete search spaces!

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_jobs : int
            Number of parallel jobs.
        show_progress_bar : bool
            Show optimization progress.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        search_space = {}
        
        for param_name, param_config in self.st_kwargs.items():
            param_type = param_config['type']
            
            if param_type == 'int':
                low = param_config['low']
                high = param_config['high']
                step = param_config.get('step', 1)
                search_space[param_name] = list(range(low, high + 1, step))
            
            elif param_type == 'categorical':
                search_space[param_name] = param_config['choices']
            
            elif param_type == 'float':
                raise ValueError(
                    f"BruteForceSampler doesn't support continuous float parameters. "
                    f"Parameter '{param_name}' is float. Use GridSampler instead, or "
                    f"discretize the float parameter."
                )
        
        total_trials = np.prod([len(values) for values in search_space.values()])
        
        sampler = BruteForceSampler(search_space)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=int(total_trials),
            n_jobs=n_jobs,
            show_progress_bar=show_progress_bar
        )
        
        return study.best_params, self._get_trials_df(study)

    def opt_random(
            self,
            data: pd.DataFrame,
            objective: str,
            n_trials: int = 100,
            n_jobs: int = 1,
            timeout: Optional[float] = None,
            show_progress_bar: bool = True,
            seed: Optional[int] = None
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Random Search.
        
        **Best for:** Baseline comparison, very high-dimensional spaces.
        **Speed:** Fast, fully parallelizable.
        **Sample Efficiency:** Poor, but simple and reliable.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs.
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        sampler = RandomSampler(seed=seed)
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )
        
        return study.best_params, self._get_trials_df(study)

    def opt_tpe_with_pruning(
            self,
            data: pd.DataFrame,
            objective: str,
            n_trials: int = 100,
            n_jobs: int = 1,
            timeout: Optional[float] = None,
            show_progress_bar: bool = True,
            pruner: str = 'median',
            **pruner_kwargs: Any
        ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        TPE optimization with early stopping (pruning).
        
        **Best for:** When you can evaluate strategies incrementally (e.g., by date ranges).
        **Speed:** Much faster - stops bad trials early.
        **Sample Efficiency:** Excellent - evaluates many more configurations.
        
        **Note:** Requires your strategy to support intermediate reporting.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs.
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        pruner : str
            Pruner type: 'median', 'successive_halving', 'hyperband', 'threshold', 'percentile'.
        **pruner_kwargs
            Additional arguments for the chosen pruner.

        Returns
        -------
        Tuple[Dict[str, Any], pd.DataFrame]
            Best parameters and DataFrame of all trial results.
        """
        if pruner == 'median':
            pruner_obj = MedianPruner(**pruner_kwargs)
        elif pruner == 'successive_halving':
            pruner_obj = SuccessiveHalvingPruner(**pruner_kwargs)
        elif pruner == 'hyperband':
            pruner_obj = HyperbandPruner(**pruner_kwargs)
        elif pruner == 'threshold':
            pruner_obj = ThresholdPruner(**pruner_kwargs)
        elif pruner == 'percentile':
            pruner_obj = PercentilePruner(**pruner_kwargs)
        else:
            pruner_obj = MedianPruner()
        
        sampler = TPESampler()
        
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler,
            pruner=pruner_obj
        )
        
        study.optimize(
            self._create_objective(data, objective),
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )

        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise ValueError(
                'No trials are completed yet. All trials were pruned or failed. '
                'Check that the training data is not empty and the strategy produces at least one trade '
                'for some parameter combination.'
            )

        return study.best_params, self._get_trials_df(study)
    
    def _strategy_run(self, data: pd.DataFrame, **kwargs: Any) -> pd.Series:
        """
        Run the backtest strategy and return statistics Series.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data.
        **kwargs : Any
            Strategy constructor arguments.

        Returns
        -------
        pd.Series
            Strategy performance stats; empty Series if no trades.
        """
        st = self.st(data=data, **kwargs)
        trades, _ = st.run()
        
        if trades.empty:
            return pd.Series()
        
        stats, _ = TradeStatistics(
            trades=trades,
            df=data,
            market_side=st.market_side,
            commission=st.commission
        ).bt_stats()
        
        return stats
