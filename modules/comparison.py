import pandas as pd
import numpy as np
from .prediction import predict_price, format_inr

def build_comparison_matrix(selected_df: pd.DataFrame) -> dict:
    """
    Build a side-by-side spec comparison matrix for 2-3 selected laptops.
    Highlights differences and calculates price deltas.
    """
    if selected_df.empty or len(selected_df) < 2:
        return {"error": "Please select at least 2 laptops to compare."}

    # Generate ML predictions if not already present
    working_df = selected_df.copy()
    if 'Predicted_Price' not in working_df.columns:
        preds = predict_price(working_df)
        working_df['Predicted_Price'] = np.round(preds, 2)

    specs = [
        ("Company / Brand", "Company"),
        ("Model Name", "Model_Name"),
        ("Actual Market Price", "Price"),
        ("ML Predicted Price", "Predicted_Price"),
        ("RAM (GB)", "RAM"),
        ("Processor", "Processor"),
        ("GPU", "GPU"),
        ("Storage (GB)", "Storage"),
        ("Operating System", "Operating_System"),
        ("Screen Resolution", "Screen_Resolution"),
        ("Storage Type", "Memory"),
    ]

    columns = [f"Laptop {i+1}: {row['Model_Name']}" for i, (_, row) in enumerate(working_df.iterrows())]
    matrix = []

    for label, col in specs:
        row_vals = []
        is_differing = False
        vals = working_df[col].tolist()

        # Format values
        formatted_vals = []
        for v in vals:
            if col in ['Price', 'Predicted_Price']:
                formatted_vals.append(format_inr(v))
            elif col in ['RAM', 'Storage']:
                formatted_vals.append(f"{int(v)} GB")
            else:
                formatted_vals.append(str(v))

        # Check if values differ across selected laptops
        if len(set(str(v) for v in vals)) > 1:
            is_differing = True

        matrix.append({
            "Specification": label,
            "values": formatted_vals,
            "differing": is_differing,
            "raw_values": vals
        })

    # Calculate price difference
    min_actual = working_df['Price'].min()
    max_actual = working_df['Price'].max()
    actual_diff = max_actual - min_actual

    min_pred = working_df['Predicted_Price'].min()
    max_pred = working_df['Predicted_Price'].max()
    pred_diff = max_pred - min_pred

    return {
        "columns": columns,
        "matrix": matrix,
        "raw_df": working_df,
        "actual_price_diff": actual_diff,
        "pred_price_diff": pred_diff,
        "cheapest_actual_model": working_df.loc[working_df['Price'].idxmin()]['Model_Name'],
        "cheapest_pred_model": working_df.loc[working_df['Predicted_Price'].idxmin()]['Model_Name'],
    }

