import pandas as pd
from .data_loader import load_laptop_catalog
from .history import get_history_df
from .prediction import predict_single, format_inr
from .pdf_generator import get_processor_generation

def get_all_selectable_laptops(catalog_df: pd.DataFrame = None) -> list:
    """
    Assemble all available laptops from the verified dataset catalog and SQLite prediction history.
    Returns a unified list of laptop specification dictionaries with ML predicted prices.
    """
    if catalog_df is None:
        catalog_df = load_laptop_catalog()

    laptops = []

    # 1. Ingest from verified catalog records
    for idx, row in catalog_df.iterrows():
        comp = str(row['Company'])
        model = str(row['Model_Name'])
        proc = str(row['Processor'])
        ram = int(row['RAM'])
        storage = int(row['Storage'])
        gpu = str(row['GPU'])
        res = str(row.get('Screen_Resolution', '1920x1080'))
        mem = str(row.get('Memory', 'SSD'))
        os_name = str(row.get('Operating_System', 'Windows'))

        # Run ML model to obtain genuine predicted price
        pred_price = predict_single(
            ram=ram, storage=storage, processor=proc,
            company=comp, screen_resolution=res,
            memory=mem, operating_system=os_name, gpu=gpu
        )

        laptops.append({
            'id': f"CAT-{idx+1:03d}",
            'source': 'Catalog Dataset',
            'Company': comp,
            'Model_Name': model,
            'Processor': proc,
            'Processor_Gen': get_processor_generation(proc),
            'RAM': ram,
            'Storage': storage,
            'Memory': mem,
            'GPU': gpu,
            'Operating_System': os_name,
            'Screen_Resolution': res,
            'Predicted_Price': pred_price,
            'Display_Label': f"{comp} {model} ({proc}, {ram}GB RAM, {storage}GB {mem}) — {format_inr(pred_price)}"
        })

    # 2. Ingest from previous prediction history
    hist_df = get_history_df()
    if not hist_df.empty:
        for idx, row in hist_df.iterrows():
            comp = str(row['company'])
            proc = str(row['processor'])
            ram = int(row['ram'])
            storage = int(row['storage'])
            gpu = str(row['gpu'])
            res = str(row.get('screen_resolution', '1920x1080'))
            mem = str(row.get('memory', 'SSD'))
            os_name = str(row.get('operating_system', 'Windows'))
            pred_price = float(row['predicted_price'])
            model_name = f"{comp} {proc} Prediction #{row['id']}"

            laptops.append({
                'id': f"HIST-{row['id']}",
                'source': 'Prediction History',
                'Company': comp,
                'Model_Name': model_name,
                'Processor': proc,
                'Processor_Gen': get_processor_generation(proc),
                'RAM': ram,
                'Storage': storage,
                'Memory': mem,
                'GPU': gpu,
                'Operating_System': os_name,
                'Screen_Resolution': res,
                'Predicted_Price': pred_price,
                'Display_Label': f"★ [History] {model_name} ({ram}GB RAM, {storage}GB {mem}) — {format_inr(pred_price)}"
            })

    return laptops

def filter_laptops_by_search(
    laptops: list,
    search_query: str = "",
    selected_brand: str = "All Brands",
    selected_source: str = "All Sources",
    brand: str = None,
    source: str = None
) -> list:
    """
    Filter the unified laptop collection based on search query, brand, and source.
    """
    if brand is not None:
        selected_brand = brand
    if source is not None:
        selected_source = source

    filtered = laptops

    if selected_source != "All Sources":
        filtered = [l for l in filtered if l['source'] == selected_source]

    if selected_brand != "All Brands":
        filtered = [l for l in filtered if l['Company'].lower() == selected_brand.lower()]

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        filtered = [
            l for l in filtered
            if q in l['Company'].lower() or q in l['Model_Name'].lower() or q in l['Processor'].lower()
        ]

    return filtered
