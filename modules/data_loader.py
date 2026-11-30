import os
import pandas as pd

def get_base_dir():
    """
    Dynamically locate the directory containing application assets (model, data, modules).
    Searches current script dir, parent dirs, and known subdirectories.
    """
    candidates = [
        os.path.dirname(os.path.abspath(__file__)),  # modules/
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # app dir
        os.getcwd(),  # Current working directory
        os.path.join(os.getcwd(), 'lap'),
        os.path.join(os.getcwd(), 'Laptop-Price-Predictor-System-main'),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, 'laptop_price_model.pkl')):
            return c
    # Fallback to the parent of modules/
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def get_model_path():
    base = get_base_dir()
    primary = os.path.join(base, 'laptop_price_model.pkl')
    if os.path.exists(primary):
        return primary
    # Search candidates
    for c in [os.getcwd(), os.path.join(os.getcwd(), 'lap'), os.path.join(os.getcwd(), 'Laptop-Price-Predictor-System-main')]:
        p = os.path.join(c, 'laptop_price_model.pkl')
        if os.path.exists(p):
            return p
    return primary

def get_catalog_path():
    base = get_base_dir()
    primary = os.path.join(base, 'data', 'laptops_catalog.csv')
    if os.path.exists(primary):
        return primary
    for c in [base, os.getcwd(), os.path.join(os.getcwd(), 'lap'), os.path.join(os.getcwd(), 'Laptop-Price-Predictor-System-main')]:
        p = os.path.join(c, 'data', 'laptops_catalog.csv')
        if os.path.exists(p):
            return p
    return primary

def load_laptop_catalog():
    """
    Load and return the verified laptop catalog dataset.
    """
    path = get_catalog_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"Laptop catalog CSV not found at {path}")
    df = pd.read_csv(path)
    # Ensure correct types
    df['RAM'] = df['RAM'].astype(int)
    df['Storage'] = df['Storage'].astype(int)
    df['Price'] = df['Price'].astype(float)
    return df

