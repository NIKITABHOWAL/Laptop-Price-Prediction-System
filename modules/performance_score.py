import pandas as pd
import numpy as np

# Grounded normalization maps based on comparative hardware class tiers
CPU_BENCHMARK_TIERS = {
    "i3": 38.0,
    "AMD RYZEN 5": 66.0,
    "i5": 72.0,
    "i7": 86.0,
    "AMD RYZEN 9": 93.0,
    "i9": 98.0
}

GPU_BENCHMARK_TIERS = {
    "INTEL": 32.0,     # Integrated Intel UHD/Iris Xe
    "AMD": 64.0,       # Dedicated Radeon / High-end Vega
    "GEFORCE": 78.0,   # GeForce RTX/GTX mid-tier discrete
    "NVIDIA": 92.0     # NVIDIA dedicated high-performance RTX/Quadro
}

def calculate_ram_score(ram_gb: int) -> float:
    """
    Log-normalized RAM scoring with diminishing returns:
    4GB: 30 pts, 8GB: 55 pts, 16GB: 80 pts, 32GB: 95 pts, 64GB+: 100 pts
    """
    if ram_gb <= 4:
        return 30.0
    elif ram_gb <= 8:
        return 55.0
    elif ram_gb <= 16:
        return 80.0
    elif ram_gb <= 32:
        return 95.0
    else:
        return 100.0

def calculate_performance_score(row_or_dict: dict) -> dict:
    """
    Calculate normalized CPU, RAM, GPU, and Overall Performance Scores (0-100).
    Documented Formula:
      Overall_Score = 0.35 * CPU_Score + 0.35 * RAM_Score + 0.30 * GPU_Score
    """
    processor = row_or_dict.get('Processor', 'i5')
    gpu = row_or_dict.get('GPU', 'INTEL')
    ram = int(row_or_dict.get('RAM', 8))

    cpu_score = CPU_BENCHMARK_TIERS.get(processor, 50.0)
    gpu_score = GPU_BENCHMARK_TIERS.get(gpu, 40.0)
    ram_score = calculate_ram_score(ram)

    overall_score = np.round((0.35 * cpu_score) + (0.35 * ram_score) + (0.30 * gpu_score), 1)

    return {
        "Overall_Score": float(overall_score),
        "CPU_Score": float(cpu_score),
        "RAM_Score": float(ram_score),
        "GPU_Score": float(gpu_score),
        "Methodology": (
            "Custom analytical hardware specification metric calculated via normalized "
            "tier weighting: 35% Processor tier, 35% RAM capacity, and 30% GPU class. "
            "Note: This is an analytical comparative index, not a synthetic hardware benchmark run."
        )
    }

def add_performance_scores_to_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append performance score metrics to a DataFrame.
    """
    scored_df = df.copy()
    scores = scored_df.apply(lambda r: calculate_performance_score(r), axis=1)
    scored_df['Performance_Score'] = [s['Overall_Score'] for s in scores]
    scored_df['CPU_Score'] = [s['CPU_Score'] for s in scores]
    scored_df['RAM_Score'] = [s['RAM_Score'] for s in scores]
    scored_df['GPU_Score'] = [s['GPU_Score'] for s in scores]
    return scored_df

