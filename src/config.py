# Configuration settings for the pharmacy demand forecasting system

CONFIG = {
    'test_weeks': 4,
    'forecast_horizon': 4,
    'random_seed': 42,
    'optuna_trials': 50,
    'lag_periods': [1, 2, 3, 4, 8, 12],
    'rolling_windows': [2, 4, 8, 12],
    'ensemble_weights': {
        'catboost': 0.95,
        'sarima': 0.05
    }
}

FEATURE_COLS = [
    'week_number',
    'qty_lag_1', 'qty_lag_2', 'qty_lag_3', 'qty_lag_4', 'qty_lag_8', 'qty_lag_12',
    'qty_roll_mean_2', 'qty_roll_mean_4', 'qty_roll_mean_8', 'qty_roll_mean_12',
    'qty_roll_std_2', 'qty_roll_std_4', 'qty_roll_std_8', 'qty_roll_std_12',
    'max_substitute_qty', 'substitute_qty_lag_1', 'substitute_qty_lag_2',
    'max_market_share', 'max_ingredient_market',
    'product_mean_qty', 'product_std_qty', 'product_min_qty', 'product_max_qty',
    'product_weeks_sold', 'product_name_encoded'
]

PRODUCT_STAT_COLS = ['product_mean_qty', 'product_std_qty', 'product_min_qty',
                     'product_max_qty', 'product_weeks_sold']