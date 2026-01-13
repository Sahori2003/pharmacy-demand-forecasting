# Pharmacy Demand Forecasting System

A production-ready machine learning system for forecasting weekly drug demand in pharmacies using ensemble modeling (CatBoost + SARIMA).

## Project Structure

```
├── src/                          # Source code
│   ├── __init__.py
│   ├── config.py                # Configuration settings and feature definitions
│   ├── data/                    # Data loading and preprocessing
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── features/                # Feature engineering
│   │   ├── __init__.py
│   │   └── engineering.py
│   └── models/                  # Model training and evaluation
│       ├── __init__.py
│       ├── training.py
│       └── evaluation.py
├── data/                        # Data files (train_data.xlsx, test_data.xlsx)
├── models/                      # Trained models and parameters
├── notebooks/                   # Jupyter notebooks (original development)
├── reports/                     # Output reports and forecasts
├── logs/                        # Pipeline execution logs
├── main.py                      # Main execution script
├── requirements.txt             # Python dependencies
└── README.md
```

## Features

- **Time Series Forecasting**: Weekly demand prediction using historical sales data
- **Ensemble Modeling**: Combines CatBoost (tree-based) and SARIMA (statistical) models
- **Feature Engineering**: Lags, rolling statistics, competition analysis, product statistics
- **Hyperparameter Optimization**: Optuna-based tuning for CatBoost parameters
- **Production Ready**: Modular code, logging, error handling, type hints

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Place your training data (`train_data.xlsx`) and test data (`test_data.xlsx`) in the `data/` directory
2. Run the pipeline:
   ```bash
   python main.py
   ```

The system will:
- Load and preprocess the data
- Engineer features
- Train models (SARIMA and CatBoost)
- Generate ensemble forecasts
- Evaluate performance
- Save results to `reports/final_forecasts.csv`

## Configuration

Modify `src/config.py` to adjust:
- Forecast horizon
- Model hyperparameters
- Feature engineering settings
- Ensemble weights

## Model Details

### CatBoost Model
- Loss function: MAPE
- Features: Time lags, rolling statistics, competition metrics, product stats
- Categorical features: Encoded product names

### SARIMA Model
- Seasonal ARIMA with automatic parameter selection
- Fitted per product individually

### Ensemble
- Weighted average: 95% CatBoost + 5% SARIMA

## Evaluation Metrics

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score

## Development

The original Jupyter notebook (`notebooks/FinalTest_clean.ipynb`) contains the exploratory analysis and model development. The production code in `src/` maintains identical functionality while providing better structure, logging, and maintainability.

## Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

## License

This project is intended for educational and demonstration purposes.
