import pandas as pd
import numpy as np
import pygad

from backtester.engine import TradeStatistics

class OptimizationModels:

    def __init__(self, strategy, **kwargs) -> None:
        
        self.st = strategy
        self.kwargs = kwargs
    
    def fn_objective(self, stats: pd.Series, objective: str = 'Returns_MaxDrawdown_Ratio') -> float:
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

    def opt_genetic_algorithm(self, data: pd.DataFrame, objective: str, **kwargs):

        def st_fitness_func(ga_instance, solution, solution_idx):
            solution_kwargs = dict(zip(list(self.kwargs.keys()), list(solution)))
            _, stats = self._strategy_run(data, **solution_kwargs)
            return self.fn_objective(stats, objective)

        ga_instance = pygad.GA(fitness_func=st_fitness_func, **kwargs)
        ga_instance.run()

        return dict(zip(list(self.kwargs.keys()), list(ga_instance.best_solution()[0])))
    
    def _strategy_run(self, data: pd.DataFrame, **kwargs) -> tuple:
        """Run the backtest strategy on the provided data"""

        trades, _ = self.st(data=data, **kwargs).run()
        if trades.empty:
            return pd.DataFrame(), pd.Series()
        
        stats = TradeStatistics(trades=trades, df=data).bt_stats()
        return trades, stats
