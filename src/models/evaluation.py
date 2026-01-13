"""
Model evaluation module.
Contains functions for calculating metrics and visualization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive evaluation metrics."""
    y_true_safe = y_true.replace(0, 1e-6)

    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAPE': np.mean(np.abs((y_true_safe - y_pred) / y_true_safe)) * 100,
        'R2': r2_score(y_true, y_pred)
    }


def plot_forecast_comparison(df: pd.DataFrame, product_name: str):
    """Visualize forecast vs actual for a specific product."""
    product_df = df[df['product_name'] == product_name].copy()

    plt.figure(figsize=(12, 6))
    plt.plot(product_df['week_number'], product_df['qty_actual'],
             label='Actual', marker='o', linewidth=2, color='black')
    plt.plot(product_df['week_number'], product_df['qty_ensemble_final'],
             label='Ensemble Forecast', marker='X', linewidth=2,
             linestyle='--', color='red')

    plt.title(f'Forecast Comparison: {product_name}', fontsize=14)
    plt.xlabel('Week Number')
    plt.ylabel('Quantity')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()