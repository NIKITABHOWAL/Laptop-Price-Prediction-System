import datetime
import pandas as pd
import streamlit as st
from .laptop_selector import get_all_selectable_laptops, filter_laptops_by_search
from .comparison_service import build_laptop_comparison_data
from .pdf_generator import generate_focused_laptop_pdf
from .prediction import format_inr

def render_prediction_reports_tab(catalog_df: pd.DataFrame = None):
    """
    Interactive, customizable Prediction Reports dashboard.
    Structured into four clean sections:
      1. Select Laptop
      2. Laptop Information Preview
      3. Customize Your Report
      4. Optional Laptop Comparison
    Terminating in one primary action button: 'Download Customized PDF Report'.
    """
    st.markdown("<div class='main-header'>📑 Prediction Reports & Valuation Document Center</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>Interactively select any catalog or previously predicted laptop, customize "
        "report sections, optionally compare hardware configurations side-by-side, and download an official business PDF.</div>",
        unsafe_allow_html=True
    )

    # Ingest unified laptop dataset (catalog + session history)
    all_laptops = get_all_selectable_laptops(catalog_df)

    if not all_laptops:
        st.info("Please generate a laptop price prediction before downloading the report.")
        return

    # =========================================================================
    # 1. SELECT LAPTOP
    # =========================================================================
    st.markdown("### 1. Select Laptop")
    s_col1, s_col2, s_col3 = st.columns([2, 1, 1])

    with s_col1:
        search_query = st.text_input("🔍 Search Laptop by Name, Model, or CPU:", placeholder="e.g. ThinkPad, MacBook, i7, Ryzen...")
    with s_col2:
        brands = ["All Brands"] + sorted(list(set(l['Company'] for l in all_laptops)))
        selected_brand = st.selectbox("Filter Brand:", brands)
    with s_col3:
        source_options = ["All Sources", "Catalog Dataset", "Prediction History"]
        selected_source = st.selectbox("Record Source:", source_options)

    filtered_laptops = filter_laptops_by_search(
        all_laptops,
        search_query=search_query,
        selected_brand=selected_brand,
        selected_source=selected_source
    )

    if not filtered_laptops:
        st.warning("No laptops match your search filter criteria. Displaying full collection.")
        filtered_laptops = all_laptops

    laptop_labels = [l['Display_Label'] for l in filtered_laptops]
    selected_idx = st.selectbox(
        "Select Primary Target Laptop:",
        range(len(filtered_laptops)),
        format_func=lambda i: laptop_labels[i]
    )
    primary_laptop = filtered_laptops[selected_idx]

    st.markdown("---")

    # =========================================================================
    # 2. LAPTOP INFORMATION PREVIEW
    # =========================================================================
    st.markdown("### 2. Laptop Information Preview")
    
    st.markdown(f"""
    <div style='background-color:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; padding:18px 24px; margin-bottom:20px;'>
        <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
            <div>
                <span style='background-color:#E0E7FF; color:#3730A3; font-size:0.75rem; font-weight:700; padding:2px 10px; border-radius:12px;'>
                    {primary_laptop['source'].upper()}
                </span>
                <h3 style='margin:8px 0 4px 0; color:#1E3A8A; font-size:1.35rem;'>
                    {primary_laptop['Company']} {primary_laptop['Model_Name']}
                </h3>
                <p style='color:#475569; margin:0 0 12px 0; font-size:0.9rem;'>
                    <b>Architecture:</b> {primary_laptop['Processor_Gen']} &nbsp;|&nbsp; 
                    <b>Operating System:</b> {primary_laptop['Operating_System']}
                </p>
            </div>
            <div style='text-align:right;'>
                <span style='font-size:0.8rem; color:#64748B;'>ML Estimated Valuation</span><br>
                <span style='font-size:1.75rem; font-weight:800; color:#059669;'>{format_inr(primary_laptop['Predicted_Price'])}</span>
            </div>
        </div>
        <hr style='margin:8px 0 14px 0; border:0; border-top:1px solid #E2E8F0;'>
        <div style='display:grid; grid-template-columns: repeat(4, 1fr); gap:12px;'>
            <div><small style='color:#64748B;'>Processor</small><br><b>{primary_laptop['Processor']}</b></div>
            <div><small style='color:#64748B;'>Installed RAM</small><br><b>{primary_laptop['RAM']} GB</b></div>
            <div><small style='color:#64748B;'>Storage</small><br><b>{primary_laptop['Storage']} GB {primary_laptop['Memory']}</b></div>
            <div><small style='color:#64748B;'>Graphics (GPU)</small><br><b>{primary_laptop['GPU']}</b></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # =========================================================================
    # 3. CUSTOMIZE YOUR REPORT
    # =========================================================================
    st.markdown("### 3. Customize Your Report")
    st.caption("Select which analytical sections to include in the generated PDF valuation document.")

    select_all = st.checkbox("✅ Select All Report Sections", value=True)

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        sec_overview = st.checkbox("A. Laptop Overview & Executive Scope", value=select_all)
        sec_specs = st.checkbox("B. Complete Laptop Specifications Table", value=select_all)
        sec_price = st.checkbox("C. Predicted Price Analysis & Model Validation", value=select_all)
        sec_proc = st.checkbox("D. Processor Architecture & Computing Insights", value=select_all)
        sec_ram = st.checkbox("E. RAM Capacity & Multitasking Insights", value=select_all)
    with c_col2:
        sec_gpu = st.checkbox("F. GPU Graphics & Acceleration Insights", value=select_all)
        sec_storage = st.checkbox("G. Storage Architecture & I/O Insights", value=select_all)
        sec_overall = st.checkbox("H. Overall Hardware Tier Synergy Analysis", value=select_all)
        sec_explanation = st.checkbox("I. Price Prediction Feature Weight Explanation", value=select_all)
        sec_conclusion = st.checkbox("J. Conclusion & Assessment Summary", value=select_all)

    selected_sections = {
        'overview': sec_overview,
        'specs': sec_specs,
        'price_analysis': sec_price,
        'processor_insights': sec_proc,
        'ram_insights': sec_ram,
        'gpu_insights': sec_gpu,
        'storage_insights': sec_storage,
        'overall_analysis': sec_overall,
        'price_explanation': sec_explanation,
        'conclusion': sec_conclusion,
    }

    st.markdown("---")

    # =========================================================================
    # 4. OPTIONAL LAPTOP COMPARISON
    # =========================================================================
    st.markdown("### 4. Optional Laptop Comparison")
    st.caption("Compare up to three laptops side-by-side and optionally append a multi-device comparison section to your PDF.")

    enable_comparison = st.checkbox("Include Multi-Laptop Comparison in Report", value=False)
    comparison_data = None

    if enable_comparison:
        # Comparison laptop selector
        comparison_candidates = [l for l in all_laptops if l['id'] != primary_laptop['id']]
        comp_labels = [l['Display_Label'] for l in comparison_candidates]

        st.markdown(f"**Primary Device:** `{primary_laptop['Company']} {primary_laptop['Model_Name']}` (Baseline)")
        additional_indices = st.multiselect(
            "Select 1 or 2 Additional Laptops to Compare (Max 3 total):",
            range(len(comparison_candidates)),
            format_func=lambda i: comp_labels[i],
            max_selections=2
        )

        selected_for_comp = [primary_laptop] + [comparison_candidates[i] for i in additional_indices]

        if len(selected_for_comp) >= 2:
            comparison_data = build_laptop_comparison_data(selected_for_comp)

            # Display side-by-side comparison matrix
            st.markdown("#### Side-by-Side Hardware & Valuation Comparison")
            
            comp_table_data = []
            for r in comparison_data['rows']:
                entry = {"Attribute": r["attribute"]}
                for idx, v in enumerate(r["values"]):
                    col_header = f"Laptop {idx+1}: {selected_for_comp[idx]['Company']} {selected_for_comp[idx]['Model_Name']}"
                    entry[col_header] = v
                entry["Match Status"] = "⚠️ Different" if r["is_differing"] else "✅ Identical"
                comp_table_data.append(entry)

            comp_df = pd.DataFrame(comp_table_data)
            st.dataframe(comp_df, use_container_width=True)

            # Price difference metric
            m_c1, m_c2, m_c3 = st.columns(3)
            with m_c1:
                st.metric("Lowest Valuation", format_inr(comparison_data['min_price']), comparison_data['cheapest_laptop']['Model_Name'])
            with m_c2:
                st.metric("Highest Valuation", format_inr(comparison_data['max_price']), comparison_data['priciest_laptop']['Model_Name'])
            with m_c3:
                st.metric("Predicted Valuation Delta", format_inr(comparison_data['price_delta']))

            st.info(f"**Technical Comparison Summary:** {comparison_data['technical_summary']}")
        else:
            st.warning("Please select at least one additional laptop above to enable comparison analysis.")

    st.markdown("---")

    # =========================================================================
    # 5. SINGLE PRIMARY ACTION BUTTON: DOWNLOAD CUSTOMIZED PDF REPORT
    # =========================================================================
    # Dynamically compile the customized PDF using selected options & optional comparison
    pdf_bytes = generate_focused_laptop_pdf(
        input_specs=primary_laptop,
        predicted_price=primary_laptop['Predicted_Price'],
        selected_sections=selected_sections,
        comparison_data=comparison_data if enable_comparison else None
    )

    filename = f"Laptop_Prediction_Report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    st.download_button(
        label="Download Customized PDF Report",
        data=pdf_bytes,
        file_name=filename,
        mime="application/pdf",
        type="primary",
        use_container_width=True
    )
