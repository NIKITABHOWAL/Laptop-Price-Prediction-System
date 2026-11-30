import pandas as pd
from .prediction import format_inr

def build_laptop_comparison_data(laptops: list) -> dict:
    """
    Build a structured comparison for 2 to 3 laptops.
    Attributes compared: Brand, Model, Processor, RAM, GPU, Storage, Predicted Price.
    Returns table matrix, price difference metrics, and concise technical summary.
    """
    if len(laptops) < 2:
        return {"error": "At least 2 laptops are required for comparison."}
    if len(laptops) > 3:
        laptops = laptops[:3]

    headers = [f"Laptop {i+1}: {l['Company']} {l['Model_Name']}" for i, l in enumerate(laptops)]

    attributes = [
        ("Brand", "Company", lambda v: str(v)),
        ("Model", "Model_Name", lambda v: str(v)),
        ("Processor", "Processor", lambda v: str(v)),
        ("RAM", "RAM", lambda v: f"{int(v)} GB"),
        ("GPU", "GPU", lambda v: str(v)),
        ("Storage", "Storage", lambda v: f"{int(v)} GB"),
        ("Predicted Price", "Predicted_Price", lambda v: format_inr(v)),
    ]

    rows = []
    differences_count = 0
    similarities_count = 0

    for attr_label, key, formatter in attributes:
        vals = [l.get(key) for l in laptops]
        formatted_vals = [formatter(v) for v in vals]
        is_differing = len(set(str(v) for v in vals)) > 1

        if is_differing:
            differences_count += 1
        else:
            similarities_count += 1

        rows.append({
            "attribute": attr_label,
            "values": formatted_vals,
            "raw_values": vals,
            "is_differing": is_differing,
            "status_text": "Different" if is_differing else "Identical"
        })

    # Price differences
    prices = [float(l['Predicted_Price']) for l in laptops]
    min_price = min(prices)
    max_price = max(prices)
    price_delta = max_price - min_price

    cheapest_laptop = laptops[prices.index(min_price)]
    priciest_laptop = laptops[prices.index(max_price)]

    # Technical Comparison Summary
    summary_parts = []
    summary_parts.append(
        f"Compared {len(laptops)} laptops across 7 core hardware and valuation attributes. "
        f"Identified {differences_count} differing attributes and {similarities_count} identical specifications."
    )
    if price_delta > 0:
        summary_parts.append(
            f"The predicted valuation spans from {format_inr(min_price)} ({cheapest_laptop['Company']} {cheapest_laptop['Model_Name']}) "
            f"to {format_inr(max_price)} ({priciest_laptop['Company']} {priciest_laptop['Model_Name']}), "
            f"resulting in a predicted valuation variance of {format_inr(price_delta)}."
        )
    else:
        summary_parts.append("All compared models share identical or equivalent predicted price valuations.")

    # Highlight RAM and Processor variance
    ram_vals = [int(l['RAM']) for l in laptops]
    if len(set(ram_vals)) > 1:
        summary_parts.append(
            f"Memory varies between {min(ram_vals)} GB and {max(ram_vals)} GB RAM, directly influencing multitasking headroom."
        )

    technical_summary = " ".join(summary_parts)

    return {
        "headers": headers,
        "rows": rows,
        "laptops": laptops,
        "differences_count": differences_count,
        "similarities_count": similarities_count,
        "min_price": min_price,
        "max_price": max_price,
        "price_delta": price_delta,
        "cheapest_laptop": cheapest_laptop,
        "priciest_laptop": priciest_laptop,
        "technical_summary": technical_summary
    }
