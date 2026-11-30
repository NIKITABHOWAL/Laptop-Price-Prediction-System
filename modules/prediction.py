import os
import joblib
import pandas as pd
import numpy as np
from .data_loader import get_model_path

_LOADED_MODEL = None

# Exact known category levels extracted from the trained model pipeline
SUPPORTED_COMPANIES = ['Acer', 'Apple', 'Dell', 'HP', 'Lenovo', 'Samsung']
SUPPORTED_PROCESSORS = ['AMD RYZEN 5', 'AMD RYZEN 9', 'i3', 'i5', 'i7', 'i9']
SUPPORTED_GPUS = ['AMD', 'GEFORCE', 'INTEL', 'NVIDIA']
SUPPORTED_RESOLUTIONS = ['1280 × 720', '1366x768', '1920x1080', '2560x1440', '3840x2160', '5120 x 2880 ']
SUPPORTED_MEMORY = ['HDD', 'SSD']
SUPPORTED_OS = ['Linux', 'Windows', 'macOS']
SUPPORTED_RAM = [4, 8, 16, 32, 64, 128]
SUPPORTED_STORAGE = [128, 256, 512, 1024, 2048, 4096]

def load_prediction_model():
    """
    Safely load and cache the pre-trained Linear Regression pipeline.
    """
    global _LOADED_MODEL
    if _LOADED_MODEL is not None:
        return _LOADED_MODEL
    
    model_path = get_model_path()
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Please ensure 'laptop_price_model.pkl' exists in the application directory."
        )
    
    import sklearn.compose._column_transformer as _ct
    from collections import UserList
    if not hasattr(_ct, "_RemainderColsList"):
        class _RemainderColsList(UserList):
            pass
        _ct._RemainderColsList = _RemainderColsList

    _LOADED_MODEL = joblib.load(model_path)
    return _LOADED_MODEL

def validate_input_data(df: pd.DataFrame) -> (bool, str):
    """
    Defensively validate incoming feature values against OneHotEncoder categories
    to prevent scikit-learn from throwing unhandled CategoryNotFound errors.
    """
    required_cols = ['RAM', 'Storage', 'Processor', 'Company', 'Screen_Resolution', 'Memory', 'Operating_System', 'GPU']
    for col in required_cols:
        if col not in df.columns:
            return False, f"Missing required column: '{col}'"

    for idx, row in df.iterrows():
        if row['Company'] not in SUPPORTED_COMPANIES:
            return False, f"Unsupported Company '{row['Company']}'. Supported: {SUPPORTED_COMPANIES}"
        if row['Processor'] not in SUPPORTED_PROCESSORS:
            return False, f"Unsupported Processor '{row['Processor']}'. Supported: {SUPPORTED_PROCESSORS}"
        if row['GPU'] not in SUPPORTED_GPUS:
            return False, f"Unsupported GPU '{row['GPU']}'. Supported: {SUPPORTED_GPUS}"
        if row['Memory'] not in SUPPORTED_MEMORY:
            return False, f"Unsupported Memory '{row['Memory']}'. Supported: {SUPPORTED_MEMORY}"
        if row['Operating_System'] not in SUPPORTED_OS:
            return False, f"Unsupported Operating System '{row['Operating_System']}'. Supported: {SUPPORTED_OS}"
            
    return True, "Valid"

def predict_price(input_df: pd.DataFrame) -> np.ndarray:
    """
    Execute price prediction using the existing Linear Regression pipeline.
    Ensures feature ordering matches exactly what the model expects:
    ['RAM', 'Storage', 'Processor', 'Company', 'Screen_Resolution', 'Memory', 'Operating_System', 'GPU']
    """
    model = load_prediction_model()
    
    # Standardize column order
    expected_order = ['RAM', 'Storage', 'Processor', 'Company', 'Screen_Resolution', 'Memory', 'Operating_System', 'GPU']
    clean_df = input_df[expected_order].copy()
    
    # Cast numericals
    clean_df['RAM'] = clean_df['RAM'].astype(float)
    clean_df['Storage'] = clean_df['Storage'].astype(float)
    
    preds = model.predict(clean_df)
    # Clamp to a realistic minimum price floor if extreme linear extrapolation occurs
    preds = np.clip(preds, a_min=15000.0, a_max=None)
    return preds

def predict_single(ram, storage, processor, company, screen_resolution, memory, operating_system, gpu) -> float:
    """
    Predict price for an individual configuration.
    """
    df = pd.DataFrame([{
        'RAM': ram,
        'Storage': storage,
        'Processor': processor,
        'Company': company,
        'Screen_Resolution': screen_resolution,
        'Memory': memory,
        'Operating_System': operating_system,
        'GPU': gpu
    }])
    preds = predict_price(df)
    return float(preds[0])

def format_inr(amount: float) -> str:
    """
    Format numeric values into standard Indian Rupee notation (e.g. ₹64,990).
    """
    if pd.isna(amount):
        return "N/A"
    return f"₹{amount:,.2f}"

