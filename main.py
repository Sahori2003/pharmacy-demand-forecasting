"""
Main pipeline for pharmacy demand forecasting system.
Runs the complete end-to-end forecasting pipeline.
"""

import warnings
import json
import logging
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

import pandas as pd
import numpy as np

# Local imports
from src.config import CONFIG, FEATURE_COLS, PRODUCT_STAT_COLS
from src.data.loader import load_data, clean_data, get_week_number
from src.features.engineering import engineer_features, calculate_product_stats
from src.models.training import encode_products, train_sarima_models, optimize_catboost
from src.models.evaluation import calculate_metrics

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


def main():
    """Main forecasting pipeline."""
    logger.info("Starting pharmacy demand forecasting pipeline")

    try:
        # 1. Load Data
        logger.info("[1/7] Loading data...")
        train_raw, test_raw = load_data("data/train_data.xlsx", "data/test_data.xlsx")

        # 2. Clean Data
        logger.info("[2/7] Cleaning data...")
        train = clean_data(train_raw)
        test = clean_data(test_raw)

        train['week_number'] = get_week_number(train['date'])
        test['week_number'] = get_week_number(test['date'])

        # 3. Feature Engineering
        logger.info("[3/7] Engineering features...")
        train_fe = engineer_features(train, CONFIG)
        test_fe = engineer_features(test, CONFIG)

        # 4. Prepare Train/Test Split
        logger.info("[4/7] Preparing train/test split...")
        max_week = train_fe['week_number'].max()
        split_week = max_week - CONFIG['test_weeks']

        train_split = train_fe[train_fe['week_number'] <= split_week].copy()
        val_split = train_fe[train_fe['week_number'] > split_week].copy()

        # Calculate product stats
        product_stats = calculate_product_stats(train_split)
        train_split = train_split.merge(product_stats, on='product_name', how='left')
        val_split = val_split.merge(product_stats, on='product_name', how='left')
        test_fe = test_fe.merge(product_stats, on='product_name', how='left')

        for df in [train_split, val_split, test_fe]:
            df[PRODUCT_STAT_COLS] = df[PRODUCT_STAT_COLS].fillna(0)

        # Encode products
        train_split, val_split, le = encode_products(train_split, val_split)
        test_fe['product_name_encoded'] = test_fe['product_name'].apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else len(le.classes_))

        # Prepare feature matrices
        train_split = train_split.dropna(subset=FEATURE_COLS)
        val_split = val_split.dropna(subset=FEATURE_COLS)

        X_train = train_split[FEATURE_COLS]
        y_train = train_split['qty']
        X_val = val_split[FEATURE_COLS]
        y_val = val_split['qty']

        # 5. Train Models
        logger.info("[5/7] Training models...")

        # SARIMA
        sarima_forecasts = train_sarima_models(train_fe, CONFIG['forecast_horizon'])

        # CatBoost Optimization
        # Uncomment to re-run optimization
        best_params = optimize_catboost(X_train, y_train, X_val, y_val, CONFIG)
        with open("models/best_catboost_params.json", 'w') as f:
            json.dump(best_params, f)

        # Load pre-optimized params
        with open("models/best_catboost_params.json", 'r') as f:
            best_params = json.load(f)

        # Train final CatBoost on full data
        X_full = pd.concat([X_train, X_val])
        y_full = pd.concat([y_train, y_val])

        from catboost import CatBoostRegressor
        final_model = CatBoostRegressor(
            **best_params,
            random_seed=CONFIG['random_seed'],
            verbose=0,
            cat_features=['product_name_encoded']
        )
        final_model.fit(X_full, y_full)

        # Save model
        final_model.save_model("models/final_catboost_model.cbm")
        logger.info("Model saved to models/final_catboost_model.cbm")

        # 6. Generate Predictions
        logger.info("[6/7] Generating predictions...")
        test_fe = test_fe.fillna(0)
        X_test = test_fe[FEATURE_COLS]

        test_fe['qty_catboost_forecast'] = np.maximum(0, final_model.predict(X_test))

        # Merge SARIMA forecasts
        final_df = test_fe.merge(
            sarima_forecasts[['product_name', 'week_number', 'qty_sarima_forecast']],
            on=['product_name', 'week_number'],
            how='left'
        )
        final_df['qty_sarima_forecast'] = final_df['qty_sarima_forecast'].fillna(0)

        # Ensemble
        w_cat = CONFIG['ensemble_weights']['catboost']
        w_sar = CONFIG['ensemble_weights']['sarima']

        final_df['qty_ensemble_final'] = np.maximum(0,
            w_cat * final_df['qty_catboost_forecast'] +
            w_sar * final_df['qty_sarima_forecast']
        )
        
        final_df = final_df.merge(test[['product_name', 'week_number', 'qty']].rename(columns={'qty': 'qty_actual'}),
                                  on=['product_name', 'week_number'],how='left')


        # 7. Evaluate
        logger.info("[7/7] Evaluating results...")
        metrics = calculate_metrics(final_df['qty_actual'], final_df['qty_ensemble_final'])

        logger.info("\n" + "=" * 60)
        logger.info("FINAL ENSEMBLE PERFORMANCE")
        logger.info("=" * 60)
        for metric, value in metrics.items():
            logger.info(f"{metric:>6}: {value:.4f}")
        logger.info("=" * 60)

        # Save results
        final_df.to_csv("reports/final_forecasts.csv", index=False)
        logger.info("Results saved to reports/final_forecasts.csv")

        logger.info("Pipeline completed successfully")

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    # Create directories if they don't exist
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    main()
