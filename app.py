import os
import sys
import datetime
import pandas as pd
import numpy as np

# Compatibility shim for models pickled with scikit-learn < 1.9
# Must run BEFORE any module imports that call joblib.load()
from collections import UserList
import sklearn.compose._column_transformer as _ct
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(UserList):
        pass
    _ct._RemainderColsList = _RemainderColsList

import joblib
import streamlit as st
import plotly.graph_objects as go

# Ensure current directory (or nested project folder containing modules/) is on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_module_search_roots = [
    CURRENT_DIR,
    os.getcwd(),
    os.path.join(CURRENT_DIR, "lap"),
    os.path.join(CURRENT_DIR, "Laptop-Price-Predictor-System-main"),
]
for _root in _module_search_roots:
    if os.path.isdir(os.path.join(_root, "modules")) and _root not in sys.path:
        sys.path.insert(0, _root)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

if not any(os.path.isdir(os.path.join(p, "modules")) for p in sys.path if p):
    st.error(
        f"Missing `modules/` directory next to `app.py` (`{CURRENT_DIR}`). "
        f"Found entries: {sorted(os.listdir(CURRENT_DIR))}. "
        "Please push the `modules/`, `data/`, `database/`, and `laptop_price_model.pkl` files to your GitHub repository root."
    )
    st.stop()

from modules.data_loader import load_laptop_catalog, get_model_path
from modules.prediction import (
    load_prediction_model, predict_single, predict_price, format_inr,
    SUPPORTED_COMPANIES, SUPPORTED_PROCESSORS, SUPPORTED_GPUS,
    SUPPORTED_RESOLUTIONS, SUPPORTED_MEMORY, SUPPORTED_OS,
    SUPPORTED_RAM, SUPPORTED_STORAGE
)
from modules.laptop_recommendation import get_similar_laptops, DEFAULT_SIMILARITY_WEIGHTS
from modules.prediction_reports import render_prediction_reports_tab
from modules.finder import filter_laptops
from modules.comparison import build_comparison_matrix
from modules.recommendation import get_recommendations, PERSONA_PROFILES
from modules.price_categories import categorize_laptops, get_category_summary
from modules.performance_score import calculate_performance_score, add_performance_scores_to_df
from modules.analytics import (
    get_model_evaluation_metrics, create_brand_price_chart, create_ram_price_chart,
    create_processor_price_chart, create_price_distribution_chart,
    create_gpu_price_chart, create_actual_vs_predicted_chart
)
from modules.history import log_prediction, get_history_df, clear_prediction_history

# Page configuration
st.set_page_config(
    page_title="AI Laptop Price Predictor & Intelligence Platform",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .price-highlight {
        font-size: 1.8rem;
        font-weight: 800;
        color: #059669;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-above { background-color: #FEE2E2; color: #DC2626; border: 1px solid #FCA5A5; }
    .status-below { background-color: #DCFCE7; color: #16A34A; border: 1px solid #86EFAC; }
    .status-matches { background-color: #FEF3C7; color: #D97706; border: 1px solid #FCD34D; }
</style>
""", unsafe_allow_html=True)

# Pre-load assets
@st.cache_data
def get_cached_catalog():
    return load_laptop_catalog()

try:
    catalog_df = get_cached_catalog()
    model = load_prediction_model()
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/clouds/100/laptop.png", width=70)
st.sidebar.title("Laptop AI Platform")
st.sidebar.caption("Machine Learning Price Predictor & Recommender")

nav_selection = st.sidebar.radio(
    "Navigate to Module:",
    [
        "🏠 Platform Overview",
        "🔮 Laptop Price Predictor",
        "📑 Prediction Reports",
        "🎯 Similar Laptop Recommendations",
        "🔍 Smart Laptop Finder",
        "⚖️ Laptop Comparison",
        "💰 Interactive Budget Slider",
        "🎯 AI Recommendations",
        "🏷️ Price Categories",
        "⚡ Performance Score",
        "📈 Analytics Dashboard",
        "📜 Prediction History"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Core Model:** Scikit-learn Linear Regression\n\n"
    "**Feature Space:** 8 Features (29 One-Hot Transformed)\n\n"
    "**Dataset:** 59 Verified Market Laptop Records\n\n"
    "**Report Engine:** Multi-Page PDF Document Center"
)

# ==============================================================================
# SECTION: PLATFORM OVERVIEW
# ==============================================================================
if nav_selection == "🏠 Platform Overview":
    st.markdown("<div class='main-header'>AI-Powered Laptop Price Prediction & Intelligence Platform</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>A unified machine learning workbench combining instant Linear Regression price estimation with live market price benchmarking, content-based similar laptop recommendations, and downloadable professional PDF reports.</div>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Catalog Laptops", f"{len(catalog_df)} Models")
    with col2:
        st.metric("Average Market Price", format_inr(catalog_df['Price'].mean()))
    with col3:
        st.metric("Supported Brands", f"{len(SUPPORTED_COMPANIES)} Manufacturers")
    with col4:
        st.metric("Core Engine", "Linear Regression")

    st.markdown("### Platform Modules & Advanced Capabilities")
    f_cols1, f_cols2 = st.columns(2)
    with f_cols1:
        st.markdown("""
        - **🔮 Instant Price Predictor:** Real-time ML inference for any custom combination of RAM, Storage, CPU, GPU, and Display.
        - **📑 Prediction Reports:** Dedicated document center for compiling and downloading professional valuation reports.
        - **🎯 Similar Laptop Recommendations:** Content-based similarity engine ranking the 5 closest alternative models by weighted specs.
        - **🎯 AI Recommendations:** Workload-tailored recommendations for Gaming, Programming, Data Science, and Office Work.
        """)
    with f_cols2:
        st.markdown("""
        - **🔍 Smart Laptop Finder:** Multi-attribute filtering with on-the-fly ML price prediction.
        - **⚖️ Laptop Comparison:** Side-by-side spec variance analysis and price delta tracking across 2–3 devices.
        - **💰 Interactive Budget Slider:** Rapid budget filtering from ₹20,000 to ₹1,00,000.
        - **⚡ Performance Score & Analytics:** 0-100 normalized hardware index, Plotly charts, and SQLite prediction history.
        """)

# ==============================================================================
# SECTION: LAPTOP PRICE PREDICTOR (CLEAN PREDICTION WORKFLOW)
# ==============================================================================
elif nav_selection == "🔮 Laptop Price Predictor":
    st.markdown("<div class='main-header'>🔮 Laptop Price Predictor & Intelligence Engine</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Configure your target laptop hardware specifications below to generate an ML valuation, benchmark against actual market pricing, and discover similar laptops.</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        company = st.selectbox("Company / Brand", SUPPORTED_COMPANIES, index=2)
        processor = st.selectbox("Processor", SUPPORTED_PROCESSORS, index=3)
        ram = st.selectbox("RAM (GB)", [4, 8, 16, 32, 64], index=1)
        storage = st.selectbox("Storage (GB)", [128, 256, 512, 1024, 2048, 4096], index=2)

    with col2:
        gpu = st.selectbox("GPU", ['INTEL', 'AMD', 'NVIDIA', 'GEFORCE'], index=0)
        screen_resolution = st.selectbox("Screen Resolution", ['1920x1080', '1366x768', '3840x2160', '2560x1440', '1280 × 720', '5120 x 2880 '], index=0)
        memory = st.selectbox("Memory Type", SUPPORTED_MEMORY, index=1)
        operating_system = st.selectbox("Operating System", SUPPORTED_OS, index=1)

    with st.expander("⚙️ Recommendation Similarity Weights (Optional)"):
        st.caption("Custom Similarity Weights for Similar Laptop Recommendations:")
        w_c1, w_c2, w_c3, w_c4 = st.columns(4)
        with w_c1:
            w_cpu = st.slider("Processor Weight", 0.1, 0.6, 0.35, 0.05)
        with w_c2:
            w_gpu = st.slider("GPU Weight", 0.1, 0.6, 0.30, 0.05)
        with w_c3:
            w_ram = st.slider("RAM Weight", 0.1, 0.6, 0.20, 0.05)
        with w_c4:
            w_storage = st.slider("Storage Weight", 0.05, 0.5, 0.15, 0.05)

        custom_weights = {
            "processor": w_cpu,
            "gpu": w_gpu,
            "ram": w_ram,
            "storage": w_storage
        }

    st.markdown("---")
    predict_clicked = st.button("🚀 Predict Laptop Price", type="primary")

    if predict_clicked:
        input_specs = {
            'Company': company,
            'Processor': processor,
            'RAM': ram,
            'Storage': storage,
            'GPU': gpu,
            'Screen_Resolution': screen_resolution,
            'Memory': memory,
            'Operating_System': operating_system
        }

        # 1. Make Prediction
        pred_price = predict_single(
            ram=ram,
            storage=storage,
            processor=processor,
            company=company,
            screen_resolution=screen_resolution,
            memory=memory,
            operating_system=operating_system,
            gpu=gpu
        )

        # 2. Log in SQLite History & Session State
        st.session_state['latest_prediction'] = {
            'input_specs': input_specs,
            'predicted_price': pred_price,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        log_prediction(
            company=company,
            processor=processor,
            ram=ram,
            storage=storage,
            gpu=gpu,
            screen_resolution=screen_resolution,
            memory=memory,
            operating_system=operating_system,
            predicted_price=pred_price
        )

        # 3. Similar Laptop Recommendations
        similar_df = get_similar_laptops(
            input_specs=input_specs,
            catalog_df=catalog_df,
            top_n=5,
            weights=custom_weights,
            exclude_exact_match=True
        )

        # 4. Hardware Performance Score
        perf = calculate_performance_score({
            'Processor': processor,
            'RAM': ram,
            'GPU': gpu
        })

        st.success("✅ Price Prediction & Similarity Analysis Complete!")

        # --- PREDICTION OVERVIEW CARDS ---
        st.markdown("### 1. ML Valuation Overview")
        res_col1, res_col2 = st.columns([1, 1])
        with res_col1:
            st.markdown(f"### Estimated Price: <span class='price-highlight'>{format_inr(pred_price)}</span>", unsafe_allow_html=True)
            st.caption("Generated by scikit-learn Linear Regression Pipeline.")
            st.markdown(f"""
            - **Configuration:** {company} with {processor}
            - **Memory & Storage:** {ram} GB RAM & {storage} GB {memory}
            - **Graphics & Display:** {gpu} Graphics & {screen_resolution}
            - **Operating System:** {operating_system}
            """)

        with res_col2:
            st.markdown(f"### Hardware Performance: **{perf['Overall_Score']}/100**")
            st.progress(perf['Overall_Score'] / 100.0)
            p_c1, p_c2, p_c3 = st.columns(3)
            p_c1.metric("CPU Tier", f"{perf['CPU_Score']}/100")
            p_c2.metric("RAM Capacity", f"{perf['RAM_Score']}/100")
            p_c3.metric("GPU Class", f"{perf['GPU_Score']}/100")

        st.markdown("---")

        # --- SIMILAR LAPTOP RECOMMENDATIONS ---
        st.markdown("### 2. Top 5 Similar Laptop Recommendations")
        st.caption("Content-based similarity computed using weighted hardware specifications (Processor 35%, GPU 30%, RAM 20%, Storage 15%).")

        if not similar_df.empty:
            rec_cols = st.columns(len(similar_df))
            for idx, (_, row) in enumerate(similar_df.iterrows()):
                with rec_cols[idx]:
                    st.markdown(f"""
                    <div class='metric-card' style='text-align:left; min-height:220px;'>
                        <span style='background-color:#E0E7FF; color:#3730A3; font-weight:700; font-size:0.75rem; padding:2px 8px; border-radius:12px;'>
                            {row['Similarity_Score']}% MATCH
                        </span>
                        <h4 style='margin:8px 0 4px 0; color:#1E3A8A; font-size:1rem;'>{row['Model_Name']}</h4>
                        <p style='color:#6B7280; font-size:0.85rem; margin:0;'>{row['Company']} | {row['Processor']}</p>
                        <p style='font-size:1.15rem; font-weight:800; color:#059669; margin:8px 0;'>{format_inr(row['Price'])}</p>
                        <hr style='margin:6px 0;'>
                        <small style='color:#4B5563; font-size:0.8rem;'>
                            • RAM: {row['RAM']} GB<br>
                            • Storage: {row['Storage']} GB {row['Memory']}<br>
                            • GPU: {row['GPU']}
                        </small>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No similar laptops matching these specifications were found in the catalog.")

        st.markdown("---")
        st.info("💡 **Looking for a downloadable PDF report?** Navigate to the dedicated **'Prediction Reports'** tab in the sidebar to generate, preview, and download formal multi-page PDF documents.")

# ==============================================================================
# SECTION: DEDICATED PREDICTION REPORTS TAB (FEATURE: SEPARATE PDF REPORT TAB)
# ==============================================================================
elif nav_selection == "📑 Prediction Reports":
    render_prediction_reports_tab(catalog_df)

# ==============================================================================
# SECTION: STANDALONE SIMILAR LAPTOP RECOMMENDATIONS
# ==============================================================================
elif nav_selection == "🎯 Similar Laptop Recommendations":
    st.markdown("<div class='main-header'>🎯 Content-Based Similar Laptop Recommendations</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Find the closest alternative laptop models based on weighted mathematical similarity across Processor (35%), GPU (30%), RAM (20%), and Storage (15%).</div>", unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        target_brand = st.selectbox("Reference Brand", SUPPORTED_COMPANIES, index=2)
    with s2:
        target_proc = st.selectbox("Reference Processor", SUPPORTED_PROCESSORS, index=3)
    with s3:
        target_ram = st.selectbox("Reference RAM (GB)", [4, 8, 16, 32, 64], index=2)
    with s4:
        target_gpu = st.selectbox("Reference GPU", SUPPORTED_GPUS, index=3)

    target_storage = st.select_slider("Reference Storage (GB)", options=[128, 256, 512, 1024, 2048, 4096], value=512)

    target_specs = {
        'Company': target_brand,
        'Processor': target_proc,
        'RAM': target_ram,
        'Storage': target_storage,
        'GPU': target_gpu
    }

    recs_df = get_similar_laptops(target_specs, catalog_df, top_n=5)

    st.markdown(f"### Top 5 Closest Matching Alternatives")
    display_recs = recs_df[['Model_Name', 'Company', 'Processor', 'RAM', 'Storage', 'GPU', 'Price', 'Similarity_Score']].copy()
    display_recs['Price'] = display_recs['Price'].apply(format_inr)
    display_recs['Similarity_Score'] = display_recs['Similarity_Score'].apply(lambda s: f"{s:.1f}%")
    display_recs.rename(columns={
        'Model_Name': 'Model',
        'Price': 'Market Price',
        'Similarity_Score': 'Similarity Match'
    }, inplace=True)
    st.dataframe(display_recs, use_container_width=True)

# ==============================================================================
# SECTION: SMART LAPTOP FINDER
# ==============================================================================
elif nav_selection == "🔍 Smart Laptop Finder":
    st.markdown("<div class='main-header'>🔍 Smart Laptop Finder</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Filter the laptop catalog by budget, RAM, processor, and brand. Compare actual market prices with ML-predicted prices side by side.</div>", unsafe_allow_html=True)

    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        max_b = st.number_input("Maximum Budget (₹)", min_value=20000, max_value=300000, value=90000, step=5000)
    with f_col2:
        sel_ram = st.multiselect("Preferred RAM (GB)", options=[4, 8, 16, 32, 64], default=[8, 16])
    with f_col3:
        sel_proc = st.multiselect("Preferred Processor", options=SUPPORTED_PROCESSORS, default=['i5', 'i7', 'AMD RYZEN 5'])
    with f_col4:
        sel_brands = st.multiselect("Preferred Brand", options=SUPPORTED_COMPANIES, default=['Dell', 'HP', 'Lenovo'])

    sort_choice = st.selectbox(
        "Sort Results By:",
        [
            "Actual Price (Low to High)", "Actual Price (High to Low)",
            "Predicted Price (Low to High)", "Predicted Price (High to Low)",
            "RAM (High to Low)", "Storage (High to Low)"
        ]
    )

    results = filter_laptops(
        df=catalog_df,
        max_budget=max_b,
        preferred_ram=sel_ram,
        preferred_processors=sel_proc,
        preferred_brands=sel_brands,
        sort_by=sort_choice,
        compute_predictions=True
    )

    st.markdown(f"### Found **{len(results)}** matching laptops")
    if results.empty:
        st.warning("No laptops match the selected filters. Try broadening your budget or spec preferences.")
    else:
        display_df = results[['Model_Name', 'Company', 'RAM', 'Storage', 'Processor', 'GPU', 'Price', 'Predicted_Price', 'Price_Difference']].copy()
        display_df['Price'] = display_df['Price'].apply(format_inr)
        display_df['Predicted_Price'] = display_df['Predicted_Price'].apply(format_inr)
        display_df['Price_Difference'] = display_df['Price_Difference'].apply(format_inr)
        display_df.rename(columns={
            'Model_Name': 'Model',
            'Price': 'Actual Market Price',
            'Predicted_Price': 'ML Predicted Price',
            'Price_Difference': 'Variance (Actual - Pred)'
        }, inplace=True)
        st.dataframe(display_df, use_container_width=True)

# ==============================================================================
# SECTION: LAPTOP COMPARISON
# ==============================================================================
elif nav_selection == "⚖️ Laptop Comparison":
    st.markdown("<div class='main-header'>⚖️ Side-by-Side Laptop Comparison</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Select 2 to 3 laptops from the catalog to evaluate hardware differences, actual listed prices, and ML-predicted prices side by side.</div>", unsafe_allow_html=True)

    selected_models = st.multiselect(
        "Select 2 or 3 Laptops to Compare:",
        options=catalog_df['Model_Name'].tolist(),
        default=[catalog_df['Model_Name'].iloc[2], catalog_df['Model_Name'].iloc[14]]
    )

    if len(selected_models) < 2:
        st.info("Please select at least 2 laptops (maximum 3) to view the comparison matrix.")
    elif len(selected_models) > 3:
        st.warning("Please select a maximum of 3 laptops for optimal side-by-side readability.")
    else:
        subset = catalog_df[catalog_df['Model_Name'].isin(selected_models)]
        comp = build_comparison_matrix(subset)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.metric("Actual Price Difference", format_inr(comp['actual_price_diff']))
            st.caption(f"Cheapest actual option: **{comp['cheapest_actual_model']}**")
        with col_d2:
            st.metric("ML Predicted Price Difference", format_inr(comp['pred_price_diff']))
            st.caption(f"Cheapest predicted option: **{comp['cheapest_pred_model']}**")

        st.markdown("### Specifications Matrix")
        table_data = []
        for row in comp['matrix']:
            entry = {"Specification": row['Specification']}
            for idx, col_name in enumerate(comp['columns']):
                entry[col_name] = row['values'][idx]
            entry["Values Differ?"] = "⚠️ Different" if row['differing'] else "✅ Identical"
            table_data.append(entry)

        matrix_df = pd.DataFrame(table_data)
        st.dataframe(matrix_df, use_container_width=True)

# ==============================================================================
# SECTION: INTERACTIVE BUDGET SLIDER
# ==============================================================================
elif nav_selection == "💰 Interactive Budget Slider":
    st.markdown("<div class='main-header'>💰 Interactive Budget Slider</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Filter laptops dynamically within your preferred budget range between ₹20,000 and ₹1,00,000.</div>", unsafe_allow_html=True)

    budget_range = st.slider(
        "Select Budget Range (₹):",
        min_value=20000,
        max_value=100000,
        value=(30000, 75000),
        step=2000
    )

    sort_pref = st.radio(
        "Sort By:",
        ["Actual Price (Low to High)", "Predicted Price (Low to High)", "RAM (High to Low)"],
        horizontal=True
    )

    filtered = filter_laptops(
        df=catalog_df,
        min_budget=budget_range[0],
        max_budget=budget_range[1],
        sort_by=sort_pref,
        compute_predictions=True
    )

    st.markdown(f"### Matching Laptops: **{len(filtered)}** models found between {format_inr(budget_range[0])} and {format_inr(budget_range[1])}")

    if not filtered.empty:
        grid_cols = st.columns(3)
        for i, (_, row) in enumerate(filtered.iterrows()):
            with grid_cols[i % 3]:
                st.markdown(f"""
                <div class='metric-card' style='margin-bottom:15px; text-align:left;'>
                    <h4 style='margin:0; color:#1E3A8A;'>{row['Model_Name']}</h4>
                    <p style='color:#6B7280; font-size:0.9rem; margin:4px 0;'>{row['Company']} | {row['Processor']}</p>
                    <p style='font-size:1.2rem; font-weight:700; color:#059669; margin:4px 0;'>Actual: {format_inr(row['Price'])}</p>
                    <p style='font-size:0.9rem; color:#D97706; margin:0;'>ML Predicted: {format_inr(row['Predicted_Price'])}</p>
                    <hr style='margin:8px 0;'>
                    <small>RAM: {row['RAM']}GB | Storage: {row['Storage']}GB {row['Memory']} | GPU: {row['GPU']}</small>
                </div>
                """, unsafe_allow_html=True)

# ==============================================================================
# SECTION: AI RECOMMENDATIONS (PERSONA-BASED)
# ==============================================================================
elif nav_selection == "🎯 AI Recommendations":
    st.markdown("<div class='main-header'>🎯 AI Recommendations by Usage Persona</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Receive specialized laptop recommendations tailored to specific workloads such as Gaming, Coding, Data Science, or Office Work.</div>", unsafe_allow_html=True)

    persona_cols = st.columns([2, 2])
    with persona_cols[0]:
        selected_persona = st.selectbox("Select User Persona / Target Workload:", list(PERSONA_PROFILES.keys()), index=1)
    with persona_cols[1]:
        rec_budget = st.number_input("Maximum Budget Cap (₹, 0 for no limit):", min_value=0, max_value=250000, value=0, step=5000)

    profile_info = PERSONA_PROFILES[selected_persona]
    st.info(f"**Workload Profile: {selected_persona}** — {profile_info['description']}")

    rec_results = get_recommendations(
        catalog_df=catalog_df,
        persona=selected_persona,
        max_budget=rec_budget if rec_budget > 0 else None,
        top_n=5
    )

    if rec_results.empty:
        st.warning("No laptops in the catalog match the specified budget and persona criteria.")
    else:
        st.markdown(f"### Top Recommended Laptops for **{selected_persona}**")
        disp_recs = rec_results[['Model_Name', 'Company', 'Processor', 'RAM', 'Storage', 'GPU', 'Price', 'Predicted_Price', 'Suitability_Score']].copy()
        disp_recs['Price'] = disp_recs['Price'].apply(format_inr)
        disp_recs['Predicted_Price'] = disp_recs['Predicted_Price'].apply(format_inr)
        disp_recs['Suitability_Score'] = disp_recs['Suitability_Score'].apply(lambda s: f"{s:.1f} / 100")
        disp_recs = disp_recs.rename(columns={
            'Model_Name': 'Laptop Model',
            'Company': 'Brand',
            'Price': 'Actual Price',
            'Predicted_Price': 'ML Predicted',
            'Suitability_Score': 'Suitability Score'
        })
        st.dataframe(disp_recs, use_container_width=True)

# ==============================================================================
# SECTION: PRICE CATEGORIES
# ==============================================================================
elif nav_selection == "🏷️ Price Categories":
    st.markdown("<div class='main-header'>🏷️ Interactive Price Categories</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Explore laptops divided into Budget, Mid-Range, and Premium price segments. Thresholds are configurable below.</div>", unsafe_allow_html=True)

    th_c1, th_c2 = st.columns(2)
    with th_c1:
        budget_max = st.slider("Budget Tier Maximum (₹)", min_value=25000, max_value=60000, value=45000, step=2000)
    with th_c2:
        mid_max = st.slider("Mid-Range Tier Maximum (₹)", min_value=60000, max_value=120000, value=85000, step=5000)

    categorized = categorize_laptops(catalog_df, budget_max=budget_max, mid_max=mid_max)
    summary = get_category_summary(categorized)

    st.markdown("### Category Distribution & Averages")
    st.dataframe(summary, use_container_width=True)

    selected_category = st.radio("Select Category to View:", ["Budget", "Mid-Range", "Premium"], horizontal=True)
    filtered_cat = categorized[categorized['Category'] == selected_category]

    st.markdown(f"### Showing **{len(filtered_cat)}** laptops in **{selected_category}**")
    cat_display = filtered_cat[['Model_Name', 'Company', 'RAM', 'Storage', 'Processor', 'GPU', 'Price', 'Predicted_Price']].copy()
    cat_display['Price'] = cat_display['Price'].apply(format_inr)
    cat_display['Predicted_Price'] = cat_display['Predicted_Price'].apply(format_inr)
    cat_display.rename(columns={'Price': 'Actual Price', 'Predicted_Price': 'ML Predicted Price'}, inplace=True)
    st.dataframe(cat_display, use_container_width=True)

# ==============================================================================
# SECTION: PERFORMANCE SCORE
# ==============================================================================
elif nav_selection == "⚡ Performance Score":
    st.markdown("<div class='main-header'>⚡ Laptop Performance Score Analyzer</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Custom normalized hardware index (0–100) evaluating CPU tier (35%), RAM capacity (35%), and GPU capability (30%).</div>", unsafe_allow_html=True)

    st.caption("ℹ️ **Methodology:** Normalized analytical scoring index. Not a synthetic hardware benchmark run.")

    test_proc = st.selectbox("Processor", SUPPORTED_PROCESSORS, index=2)
    test_ram = st.select_slider("RAM (GB)", options=[4, 8, 16, 32, 64], value=16)
    test_gpu = st.selectbox("GPU Tier", SUPPORTED_GPUS, index=3)

    score_result = calculate_performance_score({
        'Processor': test_proc,
        'RAM': test_ram,
        'GPU': test_gpu
    })

    st.markdown(f"## Overall Performance Score: **{score_result['Overall_Score']}/100**")
    st.progress(score_result['Overall_Score'] / 100.0)

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Processor Score (35% Weight)", f"{score_result['CPU_Score']}/100")
    sc2.metric("RAM Capacity Score (35% Weight)", f"{score_result['RAM_Score']}/100")
    sc3.metric("GPU Class Score (30% Weight)", f"{score_result['GPU_Score']}/100")

    st.markdown("### Catalog Performance Leaderboard")
    scored_catalog = add_performance_scores_to_df(catalog_df)
    leaderboard = scored_catalog[['Model_Name', 'Company', 'Processor', 'RAM', 'GPU', 'Performance_Score', 'Price']].sort_values(by='Performance_Score', ascending=False)
    leaderboard['Price'] = leaderboard['Price'].apply(format_inr)
    st.dataframe(leaderboard.head(15), use_container_width=True)

# ==============================================================================
# SECTION: ANALYTICS DASHBOARD
# ==============================================================================
elif nav_selection == "📈 Analytics Dashboard":
    st.markdown("<div class='main-header'>📈 Interactive Analytics Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Comprehensive dataset visualization and holdout ML model evaluation metrics.</div>", unsafe_allow_html=True)

    st.markdown("### ML Model Generalization Metrics (25% Held-Out Test Split)")
    metrics = get_model_evaluation_metrics(catalog_df, test_size=0.25, random_state=42)
    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
    m_c1.metric("R² Score", f"{metrics['r2_score']:.4f}")
    m_c2.metric("Mean Absolute Error (MAE)", format_inr(metrics['mae']))
    m_c3.metric("Root Mean Squared Error (RMSE)", format_inr(metrics['rmse']))
    m_c4.metric("Test Split Ratio", metrics['split_ratio'])

    st.markdown("---")
    st.markdown("### Visual Market Analysis")

    tab1, tab2, tab3 = st.tabs(["Brand & RAM Analysis", "Processor & GPU Trends", "Actual vs Predicted Residuals"])

    with tab1:
        st.plotly_chart(create_brand_price_chart(catalog_df), use_container_width=True)
        st.plotly_chart(create_ram_price_chart(catalog_df), use_container_width=True)

    with tab2:
        st.plotly_chart(create_processor_price_chart(catalog_df), use_container_width=True)
        st.plotly_chart(create_gpu_price_chart(catalog_df), use_container_width=True)

    with tab3:
        st.plotly_chart(create_actual_vs_predicted_chart(catalog_df), use_container_width=True)
        st.plotly_chart(create_price_distribution_chart(catalog_df), use_container_width=True)

# ==============================================================================
# SECTION: PREDICTION HISTORY
# ==============================================================================
elif nav_selection == "📜 Prediction History":
    st.markdown("<div class='main-header'>📜 Prediction History Manager</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>View, compare, and manage past laptop price predictions stored persistently in SQLite.</div>", unsafe_allow_html=True)

    history_df = get_history_df()

    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.markdown(f"### Logged Predictions: **{len(history_df)}** records")
    with h_col2:
        if st.button("🗑️ Clear Prediction History", type="secondary"):
            clear_prediction_history()
            st.success("Prediction history cleared!")
            st.rerun()

    if history_df.empty:
        st.info("No prediction history recorded yet. Make predictions in the 'Laptop Price Predictor' tab to populate this log.")
    else:
        disp_history = history_df.copy()
        disp_history['predicted_price'] = disp_history['predicted_price'].apply(format_inr)
        st.dataframe(disp_history, use_container_width=True)
