import pandas as pd
import numpy as np

# Grounded comparative tiers for computing continuous distance
PROCESSOR_TIERS = {
    'i3': 1.0,
    'AMD RYZEN 5': 2.0,
    'i5': 3.0,
    'i7': 4.0,
    'AMD RYZEN 9': 5.0,
    'i9': 6.0
}

GPU_TIERS = {
    'INTEL': 1.0,
    'AMD': 2.0,
    'GEFORCE': 3.0,
    'NVIDIA': 4.0
}

DEFAULT_SIMILARITY_WEIGHTS = {
    "processor": 0.35,
    "gpu": 0.30,
    "ram": 0.20,
    "storage": 0.15
}

def compute_laptop_similarity(
    target_specs: dict,
    candidate_row: pd.Series,
    weights: dict = None
) -> float:
    """
    Compute normalized content-based similarity percentage (0 - 100%)
    between user-specified hardware configuration and a candidate laptop.
    """
    if weights is None:
        weights = DEFAULT_SIMILARITY_WEIGHTS

    w_cpu = weights.get("processor", 0.35)
    w_gpu = weights.get("gpu", 0.30)
    w_ram = weights.get("ram", 0.20)
    w_storage = weights.get("storage", 0.15)

    # Normalize weights so they sum to 1.0
    total_w = w_cpu + w_gpu + w_ram + w_storage
    if total_w <= 0:
        total_w = 1.0
    w_cpu /= total_w
    w_gpu /= total_w
    w_ram /= total_w
    w_storage /= total_w

    # 1. Processor Distance (scale 1 to 6)
    target_cpu_tier = PROCESSOR_TIERS.get(target_specs.get('Processor'), 3.0)
    cand_cpu_tier = PROCESSOR_TIERS.get(candidate_row.get('Processor'), 3.0)
    cpu_dist = abs(target_cpu_tier - cand_cpu_tier) / 5.0

    # 2. GPU Distance (scale 1 to 4)
    target_gpu_tier = GPU_TIERS.get(target_specs.get('GPU'), 1.0)
    cand_gpu_tier = GPU_TIERS.get(candidate_row.get('GPU'), 1.0)
    gpu_dist = abs(target_gpu_tier - cand_gpu_tier) / 3.0

    # 3. RAM Distance (scale 4 to 64 GB)
    target_ram = float(target_specs.get('RAM', 8))
    cand_ram = float(candidate_row.get('RAM', 8))
    ram_dist = min(1.0, abs(target_ram - cand_ram) / 60.0)

    # 4. Storage Distance (scale 128 to 4096 GB)
    target_storage = float(target_specs.get('Storage', 512))
    cand_storage = float(candidate_row.get('Storage', 512))
    storage_dist = min(1.0, abs(target_storage - cand_storage) / 3968.0)

    # Weighted Euclidean / Manhattan Distance
    total_distance = (
        w_cpu * cpu_dist +
        w_gpu * gpu_dist +
        w_ram * ram_dist +
        w_storage * storage_dist
    )

    similarity_pct = max(0.0, min(100.0, (1.0 - total_distance) * 100.0))
    return round(similarity_pct, 1)

def get_similar_laptops(
    input_specs: dict,
    catalog_df: pd.DataFrame,
    top_n: int = 5,
    weights: dict = None,
    exclude_exact_match: bool = True
) -> pd.DataFrame:
    """
    Recommend top N similar laptops based on weighted specification similarity.
    Deduplicates models and excludes identical configuration if specified.
    """
    if catalog_df.empty:
        return pd.DataFrame()

    df = catalog_df.copy()

    # Calculate similarity score for each catalog laptop
    df['Similarity_Score'] = df.apply(
        lambda row: compute_laptop_similarity(input_specs, row, weights),
        axis=1
    )

    # Filter out exact identical configurations if exclude_exact_match is True
    if exclude_exact_match:
        # Check if identical in RAM, Storage, CPU, GPU, and Brand
        is_exact = (
            (df['RAM'] == int(input_specs.get('RAM', 8))) &
            (df['Storage'] == int(input_specs.get('Storage', 512))) &
            (df['Processor'] == input_specs.get('Processor')) &
            (df['GPU'] == input_specs.get('GPU')) &
            (df['Company'] == input_specs.get('Company'))
        )
        # Only exclude if there are other candidates available
        if is_exact.sum() > 0 and len(df) > is_exact.sum():
            df = df[~is_exact]

    # Sort descending by Similarity Score, then by Price ascending
    ranked = df.sort_values(by=['Similarity_Score', 'Price'], ascending=[False, True])

    # Deduplicate by Model Name
    ranked = ranked.drop_duplicates(subset=['Model_Name'])

    return ranked.head(top_n)

