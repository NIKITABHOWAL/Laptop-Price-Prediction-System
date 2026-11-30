import pandas as pd
import numpy as np
from .prediction import predict_price

# Technical persona suitability rules and hardware weightings
PERSONA_PROFILES = {
    "Gaming": {
        "description": "High graphics horsepower, multi-core CPU, minimum 16GB RAM, fast SSD, and high-refresh display.",
        "preferred_gpus": ["NVIDIA", "GEFORCE", "AMD"],
        "gpu_weight": 0.40,
        "ram_weight": 0.25,
        "cpu_weight": 0.25,
        "storage_weight": 0.10,
        "min_ram": 16,
        "preferred_cpus": ["i7", "i9", "AMD RYZEN 9", "AMD RYZEN 5"],
    },
    "Programming and Coding": {
        "description": "Multi-threaded compiling capability, at least 16GB RAM for containers/IDEs, fast NVMe SSD, and high-res screen.",
        "preferred_gpus": ["INTEL", "AMD", "NVIDIA", "GEFORCE"],
        "gpu_weight": 0.10,
        "ram_weight": 0.40,
        "cpu_weight": 0.35,
        "storage_weight": 0.15,
        "min_ram": 8,
        "preferred_cpus": ["i5", "i7", "AMD RYZEN 5", "i9", "AMD RYZEN 9"],
    },
    "Office Work": {
        "description": "Reliable battery life, quiet thermals, cost-efficiency, 8GB+ RAM, and responsive SSD for multitasking.",
        "preferred_gpus": ["INTEL", "AMD"],
        "gpu_weight": 0.05,
        "ram_weight": 0.30,
        "cpu_weight": 0.40,
        "storage_weight": 0.25,
        "min_ram": 4,
        "preferred_cpus": ["i3", "i5", "AMD RYZEN 5"],
    },
    "Data Science": {
        "description": "Substantial RAM for large in-memory DataFrames, high core-count CPU, discrete GPU, and generous SSD storage.",
        "preferred_gpus": ["NVIDIA", "GEFORCE", "AMD"],
        "gpu_weight": 0.25,
        "ram_weight": 0.45,
        "cpu_weight": 0.20,
        "storage_weight": 0.10,
        "min_ram": 16,
        "preferred_cpus": ["i7", "i9", "AMD RYZEN 9", "i5"],
    },
    "Video Editing": {
        "description": "Color-accurate high-resolution display (2K/4K), powerful hardware acceleration GPU, fast multi-core CPU, and 16GB+ RAM.",
        "preferred_gpus": ["NVIDIA", "GEFORCE", "AMD"],
        "gpu_weight": 0.35,
        "ram_weight": 0.25,
        "cpu_weight": 0.25,
        "storage_weight": 0.15,
        "min_ram": 16,
        "preferred_cpus": ["i7", "i9", "AMD RYZEN 9"],
    },
    "Machine Learning": {
        "description": "Hardware-accelerated tensor computation with NVIDIA CUDA-capable GPU, 16GB-32GB+ system RAM, and fast storage.",
        "preferred_gpus": ["NVIDIA", "GEFORCE"],
        "gpu_weight": 0.45,
        "ram_weight": 0.30,
        "cpu_weight": 0.15,
        "storage_weight": 0.10,
        "min_ram": 16,
        "preferred_cpus": ["i7", "i9", "AMD RYZEN 9"],
    }
}

CPU_TIER_SCORES = {
    "i3": 40.0,
    "AMD RYZEN 5": 65.0,
    "i5": 70.0,
    "i7": 85.0,
    "AMD RYZEN 9": 92.0,
    "i9": 98.0
}

GPU_TIER_SCORES = {
    "INTEL": 35.0,
    "AMD": 65.0,
    "GEFORCE": 78.0,
    "NVIDIA": 92.0
}

def calculate_suitability_score(row: pd.Series, persona: str) -> float:
    """
    Calculate an analytical suitability score (0-100) based on workload requirements.
    Note: Recommendation ranking is strictly rule/content-based; 
    Linear Regression is used solely for price estimation.
    """
    profile = PERSONA_PROFILES.get(persona, PERSONA_PROFILES["Office Work"])

    # CPU score
    cpu_score = CPU_TIER_SCORES.get(row['Processor'], 50.0)

    # RAM score (scaled: 4GB -> 25, 8GB -> 50, 16GB -> 75, 32GB -> 95, 64GB+ -> 100)
    ram = row['RAM']
    if ram <= 4:
        ram_score = 25.0
    elif ram <= 8:
        ram_score = 50.0
    elif ram <= 16:
        ram_score = 75.0
    elif ram <= 32:
        ram_score = 92.0
    else:
        ram_score = 100.0

    # Minimum RAM penalty
    if ram < profile['min_ram']:
        ram_score *= 0.5

    # GPU score
    gpu_base = GPU_TIER_SCORES.get(row['GPU'], 40.0)
    if row['GPU'] in profile['preferred_gpus']:
        gpu_score = min(100.0, gpu_base * 1.1)
    else:
        gpu_score = gpu_base * 0.7

    # Storage score (SSD preference + capacity)
    storage = row['Storage']
    storage_score = min(100.0, (storage / 1024.0) * 50.0 + (50.0 if row['Memory'] == 'SSD' else 10.0))

    overall = (
        profile['cpu_weight'] * cpu_score +
        profile['ram_weight'] * ram_score +
        profile['gpu_weight'] * gpu_score +
        profile['storage_weight'] * storage_score
    )

    return np.round(np.clip(overall, 10.0, 100.0), 1)

def get_recommendations(
    catalog_df: pd.DataFrame,
    persona: str,
    max_budget: float = None,
    top_n: int = 5
) -> pd.DataFrame:
    """
    Recommend and rank laptops based on persona requirements.
    Separately calculates ML predicted prices using the Linear Regression model.
    """
    df = catalog_df.copy()

    if max_budget is not None and max_budget > 0:
        df = df[df['Price'] <= max_budget]

    if df.empty:
        return df

    # Calculate analytical recommendation score
    df['Suitability_Score'] = df.apply(lambda r: calculate_suitability_score(r, persona), axis=1)

    # Predict price using existing ML model
    preds = predict_price(df)
    df['Predicted_Price'] = np.round(preds, 2)
    df['Price_Difference'] = np.round(df['Price'] - df['Predicted_Price'], 2)

    # Sort descending by Suitability Score, then by Price ascending
    ranked = df.sort_values(by=['Suitability_Score', 'Price'], ascending=[False, True]).head(top_n)
    return ranked

