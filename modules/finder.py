import pandas as pd
from .prediction import predict_price

def filter_laptops(
    df: pd.DataFrame,
    max_budget: float = None,
    min_budget: float = None,
    preferred_ram: list = None,
    preferred_processors: list = None,
    preferred_brands: list = None,
    preferred_gpu: list = None,
    sort_by: str = "Price (Low to High)",
    compute_predictions: bool = True
) -> pd.DataFrame:
    """
    Filter catalog laptops by user preferences and budget boundaries.
    Generates ML price predictions for all matched laptops.
    """
    filtered = df.copy()

    if min_budget is not None:
        filtered = filtered[filtered['Price'] >= min_budget]
    if max_budget is not None:
        filtered = filtered[filtered['Price'] <= max_budget]

    if preferred_ram and len(preferred_ram) > 0 and 'All' not in preferred_ram:
        filtered = filtered[filtered['RAM'].isin([int(r) for r in preferred_ram])]

    if preferred_processors and len(preferred_processors) > 0 and 'All' not in preferred_processors:
        filtered = filtered[filtered['Processor'].isin(preferred_processors)]

    if preferred_brands and len(preferred_brands) > 0 and 'All' not in preferred_brands:
        filtered = filtered[filtered['Company'].isin(preferred_brands)]

    if preferred_gpu and len(preferred_gpu) > 0 and 'All' not in preferred_gpu:
        filtered = filtered[filtered['GPU'].isin(preferred_gpu)]

    if filtered.empty:
        return filtered

    if compute_predictions:
        preds = predict_price(filtered)
        filtered['Predicted_Price'] = np.round(preds, 2)
        filtered['Price_Difference'] = np.round(filtered['Price'] - filtered['Predicted_Price'], 2)

    # Sorting
    if sort_by == "Actual Price (Low to High)":
        filtered = filtered.sort_values(by='Price', ascending=True)
    elif sort_by == "Actual Price (High to Low)":
        filtered = filtered.sort_values(by='Price', ascending=False)
    elif sort_by == "Predicted Price (Low to High)" and 'Predicted_Price' in filtered.columns:
        filtered = filtered.sort_values(by='Predicted_Price', ascending=True)
    elif sort_by == "Predicted Price (High to Low)" and 'Predicted_Price' in filtered.columns:
        filtered = filtered.sort_values(by='Predicted_Price', ascending=False)
    elif sort_by == "RAM (High to Low)":
        filtered = filtered.sort_values(by='RAM', ascending=False)
    elif sort_by == "Storage (High to Low)":
        filtered = filtered.sort_values(by='Storage', ascending=False)

    return filtered

import numpy as np

