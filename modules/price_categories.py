import pandas as pd
import numpy as np
from .prediction import predict_price

DEFAULT_THRESHOLDS = {
    "budget_max": 45000.0,
    "mid_max": 85000.0
}

def categorize_laptops(
    df: pd.DataFrame,
    budget_max: float = 45000.0,
    mid_max: float = 85000.0
) -> pd.DataFrame:
    """
    Assign laptops to Budget, Mid-Range, or Premium categories
    based on configurable thresholds derived from actual market prices.
    """
    categorized = df.copy()

    def assign_category(price):
        if price <= budget_max:
            return "Budget"
        elif price <= mid_max:
            return "Mid-Range"
        else:
            return "Premium"

    categorized['Category'] = categorized['Price'].apply(assign_category)

    if 'Predicted_Price' not in categorized.columns:
        preds = predict_price(categorized)
        categorized['Predicted_Price'] = np.round(preds, 2)
        categorized['Price_Difference'] = np.round(categorized['Price'] - categorized['Predicted_Price'], 2)

    return categorized

def get_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary statistics across the three categories.
    """
    summary = df.groupby('Category').agg(
        Count=('Model_Name', 'count'),
        Min_Actual_Price=('Price', 'min'),
        Avg_Actual_Price=('Price', 'mean'),
        Max_Actual_Price=('Price', 'max'),
        Avg_Predicted_Price=('Predicted_Price', 'mean'),
        Avg_RAM=('RAM', 'mean'),
        Avg_Storage=('Storage', 'mean')
    ).reindex(['Budget', 'Mid-Range', 'Premium']).reset_index()

    return summary

