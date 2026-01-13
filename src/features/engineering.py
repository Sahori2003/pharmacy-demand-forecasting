"""
Feature engineering module.
Contains functions for creating time series features, competition features, and product statistics.
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict


def extract_ingredients(text: str) -> List[str]:
    """Extract ingredient names from composition text."""
    parts = re.split(r'\s*\+\s*', text)
    ingredients = []
    for part in parts:
        match = re.match(r'([A-Za-z\s]+)', part.strip())
        if match:
            ingredients.append(match.group(1).strip())
    return ingredients


def create_lag_features(df: pd.DataFrame, group_cols: List[str],
                       target_col: str, lags: List[int]) -> pd.DataFrame:
    """Generate lag features for time series forecasting."""
    df = df.sort_values(group_cols + ['week_number'])
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df.groupby(group_cols)[target_col].shift(lag)
    return df


def create_rolling_features(df: pd.DataFrame, group_cols: List[str],
                           target_col: str, windows: List[int]) -> pd.DataFrame:
    """Generate rolling statistics features."""
    df = df.sort_values('week_number')
    for window in windows:
        df[f'{target_col}_roll_mean_{window}'] = df.groupby(group_cols)[target_col].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f'{target_col}_roll_std_{window}'] = df.groupby(group_cols)[target_col].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )
    return df


def add_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add market competition and substitution features."""
    temp = df.copy().explode('ingredients_list').rename(
        columns={'ingredients_list': 'active_ingredient'}
    )
    temp.dropna(subset=['active_ingredient'], inplace=True)

    # Calculate market totals per ingredient
    market_totals = temp.groupby(['week_number', 'active_ingredient'])['qty'].sum().reset_index()
    market_totals.columns = ['week_number', 'active_ingredient', 'ingredient_total_qty']

    temp = temp.merge(market_totals, on=['week_number', 'active_ingredient'], how='left')
    temp['substitute_qty_per_ing'] = temp['ingredient_total_qty'] - temp['qty']

    # Aggregate to product level
    competition = temp.groupby(['product_name', 'week_number'])[
        ['substitute_qty_per_ing', 'ingredient_total_qty']
    ].max().reset_index()

    competition.rename(columns={
        'substitute_qty_per_ing': 'max_substitute_qty',
        'ingredient_total_qty': 'max_ingredient_market'
    }, inplace=True)

    df = df.merge(competition, on=['product_name', 'week_number'], how='left')
    df['max_market_share'] = (df['qty'] / df['max_ingredient_market']).fillna(0)

    # Add lags for competition features
    df = df.sort_values('week_number')
    df['substitute_qty_lag_1'] = df.groupby('product_name')['max_substitute_qty'].shift(1)
    df['substitute_qty_lag_2'] = df.groupby('product_name')['max_substitute_qty'].shift(2)

    return df


def engineer_features(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """Complete feature engineering pipeline."""
    # Weekly aggregation
    df_weekly = df.groupby(['product_name', 'Composition', 'week_number'])['qty'].sum().reset_index()

    # Extract ingredients
    df_weekly['ingredients_list'] = df_weekly['Composition'].apply(extract_ingredients)

    # Time-based features
    df_weekly = create_lag_features(df_weekly, ['product_name'], 'qty', config['lag_periods'])
    df_weekly = create_rolling_features(df_weekly, ['product_name'], 'qty', config['rolling_windows'])

    # Competition features
    df_weekly = add_competition_features(df_weekly)

    return df_weekly


def calculate_product_stats(train_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate historical product statistics."""
    stats = train_df.groupby('product_name').agg({
        'qty': ['mean', 'std', 'min', 'max'],
        'week_number': 'count'
    }).reset_index()

    stats.columns = ['product_name', 'product_mean_qty', 'product_std_qty',
                     'product_min_qty', 'product_max_qty', 'product_weeks_sold']
    return stats