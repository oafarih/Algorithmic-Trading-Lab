from typing import Any, Dict, Type, Union

import pandas as pd
import numpy as np
import pygad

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
            Keyword arguments defining parameter names and bounds for the optimizer.
        """
        self.st = strategy
        self.st_kwargs = kwargs
    
    def fn_objective(self, stats: pd.Series, objective: str = 'Returns_MaxDrawdown') -> float:
        """Calculate the objective value based on the provided statistics and objective type"""

        if stats.empty:
            return 0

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

        return value if isinstance(value, (int, float)) else 0

    def opt_genetic_algorithm(self, data: pd.DataFrame, objective: str, **kwargs: Any) -> Dict[str, Any]:
        """
        Run genetic algorithm optimization to find best strategy parameters.

        Parameters
        ----------
        data : pd.DataFrame
            OHLCV data to backtest on.
        objective : str
            Objective to maximize (e.g. 'Returns_MaxDrawdown').
        **kwargs : Any
            Passed to the genetic algorithm (e.g. num_generations, num_parents_mating).

        Returns
        -------
        Dict[str, Any]
            Best solution as a dict mapping parameter names to values.
        """

        def st_fitness_func(ga_instance, solution, solution_idx):
            solution_kwargs = dict(zip(list(self.st_kwargs.keys()), list(solution)))
            stats = self._strategy_run(data, **solution_kwargs)
            return self.fn_objective(stats, objective)

        ga_instance = pygad.GA(fitness_func=st_fitness_func, **kwargs)
        ga_instance.run()

        return dict(zip(list(self.st_kwargs.keys()), list(ga_instance.best_solution()[0])))
    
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
            Strategy performance stats (e.g. Returns, Max Drawdown); empty Series if no trades.
        """
        st = self.st(data=data, **kwargs)
        trades, _ = st.run()
        if trades.empty:
            return pd.Series()
        stats, _ = TradeStatistics(trades=trades, df=data, market_side=st.market_side, commission=st.commission).bt_stats()
        return stats
