from typing import Union

import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, fbeta_score, roc_curve, precision_recall_curve, auc
import pygad

from backtester.data.split import WalkForwardSplit

class Models:
    """Class to handle various machine learning models for trading strategies"""

    def __init__(self) -> None:
        """Initialize the models with X and y data"""

        self.models = {
            'catboost': CatBoostClassifier,
            'lightgbm': LGBMClassifier,
            'xgboost': XGBClassifier,
            'random_forest': RandomForestClassifier,
            'gradient_boosting': GradientBoostingClassifier,
            'decision_tree': DecisionTreeClassifier
        }

    def model_run(
            self,
            model_name: str,
            X_train: pd.DataFrame, y_train: pd.Series,
            X_test: Union[pd.DataFrame, None] = None, y_test: Union[pd.DataFrame, None] = None,
            **kwargs
        ) -> tuple:

        if model_name in ['catboost', 'lightgbm', 'xgboost']:
            target = y_train.value_counts()
            scale_pos_weight = target[0] / target[1]
            kwargs['scale_pos_weight'] = scale_pos_weight

        m = self.models[model_name](**kwargs)
        m.fit(X_train, y_train)

        if X_test is not None and y_test is not None:
            y_pred = pd.Series(m.predict(X_test), index=X_test.index)
            y_proba = pd.Series(m.predict_proba(X_test)[:, 1], index=X_test.index)
            stats = self.ml_stats(y_test, y_pred)
        else:
            y_pred = pd.Series(m.predict(X_train), index=X_train.index)
            y_proba = pd.Series(m.predict_proba(X_train)[:, 1], index=X_train.index)
            stats = self.ml_stats(y_train, y_pred)

        stats['Model'] = model_name
        return stats, y_pred, y_proba

    def model_opt_run(
            self,
            model_name: str,
            X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame, y_val: pd.Series,
            X_test: pd.DataFrame, y_test: pd.Series,
            objective: str = 'F05',
            **kwargs
        ) -> tuple:

        attributes = [
            ('model_name', model_name), ('objective', objective),
            ('X_train', X_train), ('y_train', y_train),
            ('X_val', X_val), ('y_val', y_val)
        ]

        for name, attr in attributes:
            setattr(self, name, attr)

        ga_instance = pygad.GA(fitness_func=self.model_fitness_func, **kwargs)
        ga_instance.run()

        for name, _ in attributes:
            delattr(self, name)

        solution, _, _ = ga_instance.best_solution()
        best_params = {k: v for k, v in zip(self.model_parameter_space(model_name).keys(), solution)}
        stats, y_pred, y_proba = self.model_run(
            model_name=model_name,
            X_train=pd.concat([X_train, X_val], axis=0), y_train=pd.concat([y_train, y_val], axis=0),
            X_test=X_test, y_test=y_test,
            **best_params
        )
        return stats, y_pred, y_proba

    def model_optimization(
            self,
            X: pd.DataFrame,
            y: pd.Series,
            model_name: str,
            objective: str = 'F05',
            **kwargs
        ) -> tuple:

        opt_ga_kwargs = kwargs.get('opt_ga_kwargs', {})
        opt_ts_kwargs = kwargs.get('opt_ts_kwargs', {})

        stats, pred = [], []
        ts_split = WalkForwardSplit(df=X, **opt_ts_kwargs)

        for train_idx, val_idx, test_idx in ts_split:

            X_train, y_train = X.loc[train_idx], y.loc[train_idx]
            X_val, y_val = X.loc[val_idx], y.loc[val_idx]
            X_test, y_test = X.loc[test_idx], y.loc[test_idx]

            stats_run, y_pred, _ = self.model_opt_run(
                model_name=model_name,
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                objective=objective,
                **opt_ga_kwargs
            )

            stats.append(stats_run)
            pred.append(y_pred)

        stats = pd.DataFrame(stats)
        pred = pd.concat(pred, axis=0)

        return stats, pred

    def model_parameter_space(self, model_name: str) -> dict:
        """Define the parameter space for hyperparameter optimization"""

        spaces = {
            'catboost': {
                'n_estimators': {'min': 300, 'max': 1500, 'step': 50},
                'max_depth': {'min': 2, 'max': 5, 'step': 1},
                'max_leaves': {'min': 5, 'max': 25, 'step': 1},
                'learning_rate': {'min': 0.005, 'max': 0.2, 'step': 0.005},
                'random_strength': {'min': 0.1, 'max': 10.0, 'step': 0.1},
                'l2_leaf_reg': {'min': 0.1, 'max': 10.0, 'step': 0.1},
                'verbose': 0
            },
            'lightgbm': {
                'n_estimators': {'min': 300, 'max': 1500, 'step': 50},
                'max_depth': {'min': 2, 'max': 5, 'step': 1},
                'max_leaves': {'min': 5, 'max': 25, 'step': 1},
                'learning_rate': {'min': 0.005, 'max': 0.2, 'step': 0.005},
                'colsample_bytree': {'min': 0.2, 'max': 1.0, 'step': 0.05},
                'reg_lambda': {'min': 0.1, 'max': 10.0, 'step': 0.1},
                'verbose': -1
            },
            'xgboost': {
                'n_estimators': {'min': 300, 'max': 1500, 'step': 50},
                'max_depth': {'min': 2, 'max': 5, 'step': 1},
                'max_leaves': {'min': 5, 'max': 25, 'step': 1},
                'learning_rate': {'min': 0.005, 'max': 0.2, 'step': 0.005},
                'colsample_bytree': {'min': 0.2, 'max': 1.0, 'step': 0.05},
                'reg_lambda': {'min': 0.1, 'max': 10.0, 'step': 0.1},
                'verbosity': 0
            },
            'decision_tree': {
                'max_depth': {'min': 2, 'max': 5, 'step': 1},
                'min_samples_split': {'min': 2, 'max': 10, 'step': 1},
                'min_samples_leaf': {'min': 1, 'max': 5, 'step': 1}
            },
            'random_forest': {
                'n_estimators': {'min': 100, 'max': 500, 'step': 50},
                'max_depth': {'min': 2, 'max': 5, 'step': 1},
                'min_samples_split': {'min': 2, 'max': 10, 'step': 1},
                'min_samples_leaf': {'min': 1, 'max': 5, 'step': 1}
            },
            'gradient_boosting': {
                'n_estimators': {'min': 100, 'max': 500, 'step': 50},
                'max_depth': {'min': 2, 'max': 5, 'step': 1},
                'learning_rate': {'min': 0.01, 'max': 0.2, 'step': 0.01},
                'min_samples_split': {'min': 2, 'max': 10, 'step': 1},
                'min_samples_leaf': {'min': 1, 'max': 5, 'step': 1},
                'subsample': {'min': 0.5, 'max': 1.0, 'step': 0.05}
            }
        }

        return spaces.get(model_name, {})

    def ml_stats(self, y_true: Union[pd.Series, list], y_pred: Union[pd.Series, list]) -> pd.Series:
        """Calculate the machine learning model statistics for binary classification."""

        if len(y_true) == 0 or len(y_pred) == 0 or len(y_true) != len(y_pred):
            return pd.Series()

        start = y_true.index[0] if isinstance(y_true, pd.Series) else 0
        end = y_true.index[-1] if isinstance(y_true, pd.Series) else len(y_true) - 1

        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred)
        fpr, tpr, _ = roc_curve(y_true, y_pred)

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f05 = fbeta_score(y_true, y_pred, beta=0.5)
        f2 = fbeta_score(y_true, y_pred, beta=2)
        pr_auc = auc(recall_curve, precision_curve)
        roc_auc = auc(fpr, tpr)

        stats = pd.Series({
            'Start': start, 'End': end,
            'Accuracy': accuracy, 'Precision': precision, 'Recall': recall,
            'F05': f05, 'F2': f2, 'PR_auc': pr_auc, 'ROC_auc': roc_auc
        })

        return stats

    def model_fitness_func(self, ga_instance, solution, solution_idx):
        """Fitness function for genetic algorithm optimization."""
        params = {k: v for k, v in zip(self.model_parameter_space(self.model_name).keys(), solution)}
        stats, _, _ = self.model_run(self.model_name, self.X_train, self.y_train, self.X_val, self.y_val, **params)
        return stats[self.objective]
