"""
Model training module.
Contains functions for training SARIMA and CatBoost models, and hyperparameter optimization.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostRegressor
import pmdarima as pm
import optuna


def encode_products(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, LabelEncoder]:
    """Encode product names for model training."""
    le = LabelEncoder()
    le.fit(train_df['product_name'])

    train_df['product_name_encoded'] = le.transform(train_df['product_name'])

    max_label = len(le.classes_)
    test_df['product_name_encoded'] = test_df['product_name'].apply(
        lambda x: le.transform([x])[0] if x in le.classes_ else max_label
    )

    return train_df, test_df, le


def train_sarima_models(df: pd.DataFrame, forecast_weeks: int) -> pd.DataFrame:
    """Train SARIMA models for each product."""
    unique_products = df['product_name'].unique()
    max_week = df['week_number'].max()
    forecast_weeks_list = list(range(max_week + 1, max_week + 1 + forecast_weeks))

    forecasts = []

    print(f"Training SARIMA for {len(unique_products)} products...")

    for product in unique_products:
        series = df[df['product_name'] == product].set_index('week_number')['qty']

        try:
            model = pm.auto_arima(
                series, seasonal=True, m=4, stepwise=True,
                suppress_warnings=True, error_action='ignore',
                max_order=10, max_p=3, max_q=3, max_P=2, max_Q=2,
            )
            forecast = model.predict(n_periods=forecast_weeks)
        except:
            forecast = np.full(forecast_weeks, series.mean())

        forecasts.append(pd.DataFrame({
            'product_name': product,
            'week_number': forecast_weeks_list,
            'qty_sarima_forecast': forecast
        }))

    return pd.concat(forecasts, ignore_index=True)


def optimize_catboost(X_train: pd.DataFrame, y_train: pd.Series,
                      X_val: pd.DataFrame, y_val: pd.Series,
                      config: Dict) -> Dict:
    """Optimize CatBoost hyperparameters using Optuna."""

    def objective(trial):
        params = {
            'loss_function': 'MAPE',
            'eval_metric': 'MAPE',
            'random_seed': config['random_seed'],
            'verbose': 0,
            'cat_features': ['product_name_encoded'],
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'depth': trial.suggest_int('depth', 5, 10),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-4, 1.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 30),
            'iterations': trial.suggest_int('iterations', 800, 3000)
        }

        try:
            model = CatBoostRegressor(**params)
            model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
            return model.get_best_score()['validation']['MAPE']
        except:
            return float('inf')

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=config['optuna_trials'], show_progress_bar=True)

    print(f"\nBest MAPE: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    return study.best_params