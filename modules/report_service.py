import uuid
import datetime
import pandas as pd
from .laptop_recommendation import get_similar_laptops
from .pdf_generator import generate_focused_laptop_pdf
from .report_history import save_generated_report

def generate_report_id() -> str:
    """
    Generate a human-readable, unique report identifier (e.g., RPT-20261110-A1B2).
    """
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    short_uuid = uuid.uuid4().hex[:4].upper()
    return f"RPT-{date_str}-{short_uuid}"

def prepare_report_payload(
    input_specs: dict,
    predicted_price: float,
    catalog_df: pd.DataFrame,
    custom_weights: dict = None
) -> dict:
    """
    Assemble the complete data payload for report generation and dashboard display.
    """
    report_id = generate_report_id()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    similar_df = get_similar_laptops(
        input_specs=input_specs,
        catalog_df=catalog_df,
        top_n=5,
        weights=custom_weights,
        exclude_exact_match=True
    )

    return {
        "report_id": report_id,
        "generation_date": now_str,
        "status": "Ready to Generate",
        "input_specs": input_specs,
        "predicted_price": predicted_price,
        "similar_laptops": similar_df
    }

def compile_and_store_report(payload: dict) -> bytes:
    """
    Compile the focused PDF document and persist it in Report History.
    """
    report_id = payload["report_id"]
    specs = payload["input_specs"]
    pred_price = payload["predicted_price"]
    gen_date = payload.get("generation_date")

    pdf_bytes = generate_focused_laptop_pdf(
        input_specs=specs,
        predicted_price=pred_price,
        report_id=report_id,
        generation_date=gen_date
    )

    save_generated_report(
        report_id=report_id,
        company=specs.get('Company', 'Unknown'),
        model_name=specs.get('Model_Name', f"{specs.get('Company', '')} {specs.get('Processor', '')}"),
        processor=specs.get('Processor', 'Unknown'),
        ram=int(specs.get('RAM', 8)),
        storage=int(specs.get('Storage', 512)),
        gpu=specs.get('GPU', 'Unknown'),
        predicted_price=pred_price,
        specs_dict=specs,
        pdf_bytes=pdf_bytes,
        status="Completed"
    )

    return pdf_bytes
