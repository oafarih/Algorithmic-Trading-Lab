from typing import Any, List, Dict, Type, Union, Optional

import pandas as pd
import numpy as np
import optuna
from optuna.samplers import (
    TPESampler,
    CmaEsSampler,
    NSGAIISampler,
    NSGAIIISampler,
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

    def fn_objective(self, stats: pd.Series, objective: str = 'Returns_MaxDrawdown') -> float:
        """Calculate the objective value based on the provided statistics and objective type"""

        if stats.empty:
            return -1000

        if objective in stats.index:
            return stats[objective]

        obj_stats = stats.copy()

        if objective == 'Returns_MaxDrawdown_Ratio':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])
            obj_stats['Max Drawdown BnH'] = np.abs(obj_stats['Max Drawdown BnH'])

            if obj_stats['Returns'] < 0:
                obj_stats['Returns'] = 0

            if obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01
            if obj_stats['Max Drawdown BnH'] < 0.01:
                obj_stats['Max Drawdown BnH'] = 0.01

            ratio_drawdown = obj_stats['Max Drawdown'] / obj_stats['Max Drawdown BnH']
            value = obj_stats['Returns'] / ratio_drawdown

        elif objective == 'Returns_MaxDrawdown':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Returns'] < 0:
                obj_stats['Returns'] = 0
            elif obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01

            value = obj_stats['Returns'] / obj_stats['Max Drawdown']

        elif objective == 'ProfitFactor_MaxDrawdown':

            obj_stats['Max Drawdown'] = np.abs(obj_stats['Max Drawdown'])

            if obj_stats['Avg Profit Factor'] < 1:
                obj_stats['Avg Profit Factor'] = 0
            elif obj_stats['Max Drawdown'] < 0.01:
                obj_stats['Max Drawdown'] = 0.01

            value = obj_stats['Avg Profit Factor'] * obj_stats['Number Of Trades'] / obj_stats['Max Drawdown']

        return value if isinstance(value, (int, float)) else -1000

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
        objective: str = 'Returns_MaxDrawdown',
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        **sampler_kwargs: Any
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        
        return study.best_params

    def opt_cmaes(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        **sampler_kwargs: Any
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        
        return study.best_params

    def opt_nsgaii(
        self,
        data: pd.DataFrame,
        objectives: List[str],
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        **sampler_kwargs: Any
    ) -> List[Dict[str, Any]]:
        """
        Non-dominated Sorting Genetic Algorithm II (NSGA-II).
        
        **Best for:** Multi-objective optimization (e.g., maximize returns AND minimize drawdown).
        **Speed:** Medium-slow.
        **Sample Efficiency:** Good for finding Pareto-optimal solutions.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objectives : List[str]
            List of objective metrics to optimize (e.g., ['Returns', 'Sharpe Ratio']).
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs.
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        **sampler_kwargs
            Additional arguments for NSGAIISampler.

        Returns
        -------
        List[Dict[str, Any]]
            List of Pareto-optimal parameter sets.
        """
        sampler = NSGAIISampler(**sampler_kwargs)
        
        study = optuna.create_study(
            directions=['maximize'] * len(objectives),
            sampler=sampler
        )
        
        def multi_objective_func(trial: optuna.Trial) -> List[float]:
            solution_kwargs = {}
            
            for param_name, param_config in self.st_kwargs.items():
                param_type = param_config['type']
                
                if param_type == 'int':
                    solution_kwargs[param_name] = trial.suggest_int(
                        param_name, param_config['low'], param_config['high']
                    )
                elif param_type == 'float':
                    solution_kwargs[param_name] = trial.suggest_float(
                        param_name, param_config['low'], param_config['high'],
                        log=param_config.get('log', False)
                    )
                elif param_type == 'categorical':
                    solution_kwargs[param_name] = trial.suggest_categorical(
                        param_name, param_config['choices']
                    )
            
            stats = self._strategy_run(data, **solution_kwargs)
            
            return [self.fn_objective(stats, obj) for obj in objectives]
        
        study.optimize(
            multi_objective_func,
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )
        
        # Return all Pareto-optimal solutions
        return [trial.params for trial in study.best_trials]

    def opt_nsgaiii(
        self,
        data: pd.DataFrame,
        objectives: List[str],
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        **sampler_kwargs: Any
    ) -> List[Dict[str, Any]]:
        """
        Non-dominated Sorting Genetic Algorithm III (NSGA-III).
        
        **Best for:** Multi-objective optimization with 3+ objectives.
        **Speed:** Medium-slow.
        **Sample Efficiency:** Better than NSGA-II for many objectives.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objectives : List[str]
            List of objective metrics (3 or more recommended).
        n_trials : int
            Number of trials to run.
        n_jobs : int
            Number of parallel jobs.
        timeout : float, optional
            Stop after this many seconds.
        show_progress_bar : bool
            Show optimization progress.
        **sampler_kwargs
            Additional arguments for NSGAIIISampler.

        Returns
        -------
        List[Dict[str, Any]]
            List of Pareto-optimal parameter sets.
        """
        sampler = NSGAIIISampler(**sampler_kwargs)
        
        study = optuna.create_study(
            directions=['maximize'] * len(objectives),
            sampler=sampler
        )
        
        def multi_objective_func(trial: optuna.Trial) -> List[float]:
            solution_kwargs = {}
            
            for param_name, param_config in self.st_kwargs.items():
                param_type = param_config['type']
                
                if param_type == 'int':
                    solution_kwargs[param_name] = trial.suggest_int(
                        param_name, param_config['low'], param_config['high']
                    )
                elif param_type == 'float':
                    solution_kwargs[param_name] = trial.suggest_float(
                        param_name, param_config['low'], param_config['high'],
                        log=param_config.get('log', False)
                    )
                elif param_type == 'categorical':
                    solution_kwargs[param_name] = trial.suggest_categorical(
                        param_name, param_config['choices']
                    )
            
            stats = self._strategy_run(data, **solution_kwargs)
            
            return [self.fn_objective(stats, obj) for obj in objectives]
        
        study.optimize(
            multi_objective_func,
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=show_progress_bar
        )
        
        return [trial.params for trial in study.best_trials]

    def opt_qmc(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        **sampler_kwargs: Any
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        
        return study.best_params

    def opt_grid(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        grid_values: Optional[Dict[str, List]] = None,
        n_jobs: int = 1,
        show_progress_bar: bool = True
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        print(f"Grid search will test {int(total_trials)} combinations")
        
        if total_trials > 10000:
            print("WARNING: Grid search will test more than 10,000 combinations!")
            print("Consider using TPE or reducing the grid size.")
        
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
        
        return study.best_params

    def opt_bruteforce(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        n_jobs: int = 1,
        show_progress_bar: bool = True
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        print(f"Brute force will test {int(total_trials)} combinations")
        
        if total_trials > 1000:
            print("WARNING: Brute force will test more than 1,000 combinations!")
            print("This may take a very long time. Consider using TPE instead.")
        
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
        
        return study.best_params

    def opt_random(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        
        return study.best_params

    def opt_tpe_with_pruning(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        n_trials: int = 100,
        n_jobs: int = 1,
        timeout: Optional[float] = None,
        show_progress_bar: bool = True,
        pruner: str = 'median',
        **pruner_kwargs: Any
    ) -> Dict[str, Any]:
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
        Dict[str, Any]
            Best parameters found.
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
        
        return study.best_params
    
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
        try:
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
        
        except Exception as e:
            print(f"Error in backtest: {e}")
            return pd.Series()

    def compare_optimizers(
        self,
        data: pd.DataFrame,
        objective: str = 'Returns_MaxDrawdown',
        n_trials: int = 100,
        n_jobs: int = 1
    ) -> pd.DataFrame:
        """
        Compare performance of different optimizers.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data for backtesting.
        objective : str
            Objective metric to maximize.
        n_trials : int
            Number of trials per optimizer.
        n_jobs : int
            Number of parallel jobs.

        Returns
        -------
        pd.DataFrame
            Comparison results with best values and parameters for each optimizer.
        """
        results = []
        
        optimizers = [
            ('TPE', self.opt_tpe),
            ('CMA-ES', self.opt_cmaes),
            ('QMC', self.opt_qmc),
            ('Random', self.opt_random)
        ]
        
        for name, opt_func in optimizers:
            print(f"\nRunning {name}...")
            best_params = opt_func(
                data=data,
                objective=objective,
                n_trials=n_trials,
                n_jobs=n_jobs,
                show_progress_bar=False
            )
            
            stats = self._strategy_run(data, **best_params)
            best_value = self.fn_objective(stats, objective)
            
            results.append({
                'Optimizer': name,
                'Best Value': best_value,
                'Best Params': best_params
            })
        
        return pd.DataFrame(results)
