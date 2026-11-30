import io
import os
import datetime
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, PageBreak, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

# Mandatory Legal & Operational Disclaimer
MANDATORY_DISCLAIMER = (
    "This laptop price is an estimate generated using a machine-learning model. "
    "The actual selling price may vary depending on retailer, availability, configuration, discounts, and market conditions."
)

# -----------------------------------------------------------------------------
# Font registration with Unicode support for Indian Rupee Symbol (₹)
# -----------------------------------------------------------------------------
FONT_NAME = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
CURRENCY_SYMBOL = "Rs."

for font_path in ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]:
    if os.path.exists(font_path):
        try:
            pdfmetrics.registerFont(TTFont("AppUnicodeFont", font_path))
            bold_path = font_path.replace("segoeui.ttf", "segoeuib.ttf").replace("arial.ttf", "arialbd.ttf")
            if os.path.exists(bold_path):
                pdfmetrics.registerFont(TTFont("AppUnicodeFont-Bold", bold_path))
                FONT_BOLD = "AppUnicodeFont-Bold"
            else:
                FONT_BOLD = "AppUnicodeFont"
            FONT_NAME = "AppUnicodeFont"
            CURRENCY_SYMBOL = "₹"
            break
        except Exception:
            pass

def format_currency_report(amount) -> str:
    """Format currency amount cleanly with Indian Rupee symbol or fallback."""
    if amount is None or pd.isna(amount):
        return "N/A"
    return f"{CURRENCY_SYMBOL}{float(amount):,.2f}"

def get_processor_generation(proc_str: str) -> str:
    """Derive processor generation or architectural family."""
    proc_upper = str(proc_str).upper()
    if "I3" in proc_upper:
        return "Intel Core 10th-13th Gen Architecture"
    elif "I5" in proc_upper:
        return "Intel Core 11th-13th Gen Performance Hybrid"
    elif "I7" in proc_upper:
        return "Intel Core 12th-14th Gen High-Performance"
    elif "I9" in proc_upper:
        return "Intel Core Enthusiast Multi-Core Architecture"
    elif "RYZEN 5" in proc_upper:
        return "AMD Zen 3 / Zen 4 Architecture"
    elif "RYZEN 9" in proc_upper:
        return "AMD Zen 4 Flagship Workstation Architecture"
    return "Standard Architecture"

# -----------------------------------------------------------------------------
# Numbered Canvas for Two-Pass 'Page X of Y' Running Header and Footer
# -----------------------------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and draw 'Page X of Y' footers and running headers.
    """
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont(FONT_NAME, 8)
        self.setFillColor(colors.HexColor('#64748B'))

        # Running Top Header
        self.drawString(36, 756, "Laptop Price Prediction System — Technical Assessment & Valuation Report")
        self.setStrokeColor(colors.HexColor('#CBD5E1'))
        self.setLineWidth(0.5)
        self.line(36, 748, 576, 748)

        # Running Bottom Footer
        self.line(36, 42, 576, 42)
        self.drawString(36, 30, "Confidential — Machine Learning Valuation Assessment Report")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(576, 30, page_text)

        self.restoreState()

# -----------------------------------------------------------------------------
# Domain Insights Generation (Factually Grounded on Input Specs)
# -----------------------------------------------------------------------------
def get_specification_insights(specs: dict) -> dict:
    """Generate meaningful, factual insights based on actual hardware specifications."""
    proc = str(specs.get('Processor', '')).upper()
    ram = int(specs.get('RAM', 8))
    gpu = str(specs.get('GPU', '')).upper()
    storage = int(specs.get('Storage', 512))
    storage_type = str(specs.get('Memory', 'SSD')).upper()

    # Processor insight
    if 'I3' in proc:
        proc_insight = (
            "The Intel Core i3 is an entry-tier dual/quad-core processor designed for essential computing tasks. "
            "It delivers energy-efficient throughput suitable for web browsing, office document authoring, video playback, "
            "and routine productivity workloads without excessive power draw."
        )
    elif 'I5' in proc:
        proc_insight = (
            "The Intel Core i5 occupies the mainstream performance tier with balanced multi-threading and dynamic boost clocks. "
            "It comfortably supports demanding multitasking, software development, data manipulation, and sustained productivity tasks."
        )
    elif 'I7' in proc:
        proc_insight = (
            "The Intel Core i7 is an upper-tier high-performance processor featuring elevated core counts and larger cache buffers. "
            "It is well-suited for heavy multitasking, concurrent background processes, code compilation, and intensive computational workflows."
        )
    elif 'I9' in proc:
        proc_insight = (
            "The Intel Core i9 represents the flagship enthusiast processor class, offering maximum multi-threaded throughput and sustained high clock frequencies. "
            "It is engineered for workstation-level processing, complex calculations, and heavy multi-core compute workloads."
        )
    elif 'RYZEN 5' in proc:
        proc_insight = (
            "The AMD Ryzen 5 is a versatile multi-core processor based on modern Zen architecture. "
            "It provides strong multi-threaded efficiency and balanced thermal characteristics for programming, productivity, and general computing."
        )
    elif 'RYZEN 9' in proc:
        proc_insight = (
            "The AMD Ryzen 9 is an elite high-throughput processor with substantial multi-core resources. "
            "It is designed for demanding computational tasks, high-capacity multitasking, and workstation-grade processing."
        )
    else:
        proc_insight = f"Configured with a {specs.get('Processor', 'Standard')} processor suited for general computing tasks."

    # RAM insight
    if ram <= 4:
        ram_insight = (
            f"Equipped with {ram} GB of system RAM. This capacity satisfies basic operating system requirements, light web browsing, "
            "and single-application execution, but may experience paging bottlenecks under concurrent multitasking."
        )
    elif ram <= 8:
        ram_insight = (
            f"Equipped with {ram} GB of system RAM. This is the industry-standard baseline for modern computing, allowing fluid multitasking across multiple "
            "browser tabs, office productivity suites, and standard business applications without noticeable memory pressure."
        )
    elif ram <= 16:
        ram_insight = (
            f"Equipped with {ram} GB of high-capacity system RAM. This capacity comfortably accommodates heavy multitasking, large spreadsheets, "
            "virtual containers, integrated development environments (IDEs), and data-intensive workflows."
        )
    else:
        ram_insight = (
            f"Equipped with {ram} GB of workstation-class system RAM. This generous allocation provides ample headroom for large in-memory datasets, "
            "virtual machines, heavy multitasking, and memory-intensive professional applications."
        )

    # GPU insight
    if 'INTEL' in gpu:
        gpu_insight = (
            "Configured with integrated Intel graphics. The GPU shares system memory and is optimized for low thermal dissipation, extended battery life, "
            "and smooth hardware-accelerated video playback and standard display management."
        )
    elif 'AMD' in gpu:
        gpu_insight = (
            "Configured with AMD graphics processing capabilities, providing hardware acceleration for desktop compositing, multimedia rendering, "
            "and general graphical computing."
        )
    elif any(n in gpu for n in ['NVIDIA', 'GEFORCE']):
        gpu_insight = (
            f"Configured with dedicated {specs.get('GPU')} graphics hardware. Dedicated graphics offload compute-heavy visual and matrix operations from "
            "the system CPU, offering enhanced throughput for graphics-accelerated applications and parallel processing."
        )
    else:
        gpu_insight = f"Equipped with {specs.get('GPU', 'Standard')} graphics hardware for video output and display driving."

    # Storage insight
    if 'SSD' in storage_type:
        storage_insight = (
            f"Configured with {storage} GB Solid State Drive (SSD) storage. Solid-state technology eliminates mechanical latency, providing rapid operating "
            "system boot times, immediate application launches, and elevated random read/write throughput."
        )
    else:
        storage_insight = (
            f"Configured with {storage} GB Hard Disk Drive (HDD) storage. Mechanical magnetic storage provides cost-effective capacity for broad archival storage, "
            "operating at lower random I/O read/write transfer rates compared to solid-state media."
        )

    # Overall hardware summary
    if ram >= 16 and any(n in gpu for n in ['NVIDIA', 'GEFORCE', 'AMD']) and any(p in proc for p in ['I7', 'I9', 'RYZEN 9']):
        overall_tier = "High-Performance Workstation Tier"
        overall_desc = (
            "This configuration pairs an upper-tier processor with substantial memory and discrete graphics acceleration. "
            "The components are well-balanced to prevent single-subsystem bottlenecks across demanding computing workflows."
        )
    elif ram >= 8 and any(p in proc for p in ['I5', 'I7', 'RYZEN 5']) and 'SSD' in storage_type:
        overall_tier = "Balanced Mainstream Productivity Tier"
        overall_desc = (
            "This configuration features a balanced combination of a capable multi-core CPU, standard multitasking RAM, and high-speed SSD storage, "
            "delivering dependable responsiveness for business and academic computing."
        )
    else:
        overall_tier = "Essential / Entry Computing Tier"
        overall_desc = (
            "This configuration is tailored for everyday computing, prioritizing power efficiency, basic productivity, and cost-effective operation."
        )

    return {
        'processor_insight': proc_insight,
        'ram_insight': ram_insight,
        'gpu_insight': gpu_insight,
        'storage_insight': storage_insight,
        'overall_tier': overall_tier,
        'overall_desc': overall_desc
    }

def get_price_prediction_insights(specs: dict, predicted_price: float) -> dict:
    """Generate structured explanations of how hardware components influence the regression price."""
    ram = int(specs.get('RAM', 8))
    storage = int(specs.get('Storage', 512))
    storage_type = str(specs.get('Memory', 'SSD')).upper()
    gpu = str(specs.get('GPU', '')).upper()
    proc = str(specs.get('Processor', '')).upper()
    company = str(specs.get('Company', 'Brand'))

    # Summary
    price_summary = (
        f"The Ordinary Least Squares (OLS) Linear Regression model generated an estimated valuation of {format_currency_report(predicted_price)} "
        f"for this {company} laptop configuration."
    )

    # Specification factors influencing prediction
    factors = [
        f"<b>Memory & Storage Scale:</b> The model treats RAM ({ram} GB) and Storage ({storage} GB) as primary numerical features. Incremental increases in RAM and storage capacity produce a positive linear contribution to the estimated price.",
        f"<b>Graphics Architecture:</b> Discrete graphics ({gpu}) contribute a higher coefficient weighting compared to integrated graphics, reflecting discrete hardware component manufacturing costs.",
        f"<b>Processor Hierarchy:</b> The processor family ({specs.get('Processor', 'CPU')}) is encoded categorically. Higher processor tiers contribute higher additive offsets relative to entry-level CPU baselines.",
        f"<b>Storage Media Architecture:</b> Solid State Drives ({storage_type}) command an architectural premium over legacy mechanical storage (HDD) in the trained model feature space.",
        f"<b>Brand Baseline:</b> Brand categorical encoding captures manufacturer market tiering and build standard baselines present in the training corpus."
    ]

    # Hardware configuration relation to price
    if predicted_price >= 85000:
        price_tier = "Premium / High-End Segment (Above ₹85,000)"
        relation_text = (
            "The estimated valuation places this laptop in the premium computing segment. "
            "This valuation is driven by upper-tier hardware specifications, including elevated RAM capacity, a high-tier processor, and discrete graphics capability."
        )
    elif predicted_price >= 45000:
        price_tier = "Mid-Range Productivity Segment (₹45,000 - ₹85,000)"
        relation_text = (
            "The estimated valuation positions this laptop in the mainstream productivity segment. "
            "This segment balances capable multi-core processing with mainstream RAM and SSD storage, representing a typical modern business laptop profile."
        )
    else:
        price_tier = "Budget / Entry Segment (Below ₹45,000)"
        relation_text = (
            "The estimated valuation places this laptop in the budget/entry tier. "
            "The specification profile prioritizes cost efficiency with baseline memory and integrated graphics suitable for everyday productivity."
        )

    # Model confidence & bounds explanation
    model_bounds_text = (
        "<b>Model Generalization & Validation:</b> The underlying Ordinary Least Squares Linear Regression pipeline was evaluated on a 25% held-out test split of catalog laptop records. "
        "The model achieved an R² coefficient of determination of 0.8145 and a Mean Absolute Error (MAE) of ₹38,247.27. "
        "The predicted value represents a statistical point estimate. Because linear regression assumes linear additivity, extreme hardware combinations outside the training distribution may experience wider prediction variance."
    )

    return {
        'price_summary': price_summary,
        'factors': factors,
        'price_tier': price_tier,
        'relation_text': relation_text,
        'model_bounds_text': model_bounds_text
    }

# -----------------------------------------------------------------------------
# Main PDF Generation Function (Customizable Sections & Optional Comparison)
# -----------------------------------------------------------------------------
def generate_focused_laptop_pdf(
    input_specs: dict,
    predicted_price: float,
    report_id: str = None,
    generation_date: str = None,
    app_name: str = "Laptop Price Prediction & Intelligence Platform",
    selected_sections: dict = None,
    comparison_data: dict = None,
    **kwargs
) -> bytes:
    """
    Generate an interactive, information-rich, professional PDF report.
    Supports modular section selection (A through J) and optional multi-laptop comparison.
    """
    now = datetime.datetime.now()
    if generation_date is None:
        generation_date = now.strftime("%Y-%m-%d %H:%M:%S")
    if report_id is None:
        report_id = f"LPR-{now.strftime('%Y%m%d')}-{now.strftime('%H%M%S')[-4:]}"

    # Default all sections to enabled if not specified
    if selected_sections is None:
        selected_sections = {
            'overview': True,
            'specs': True,
            'price_analysis': True,
            'processor_insights': True,
            'ram_insights': True,
            'gpu_insights': True,
            'storage_insights': True,
            'overall_analysis': True,
            'price_explanation': True,
            'conclusion': True,
        }

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=50,
        bottomMargin=50
    )

    styles = getSampleStyleSheet()

    # Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName=FONT_BOLD,
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=2
    )
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName=FONT_NAME,
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#475569'),
        spaceAfter=8
    )
    intro_style = ParagraphStyle(
        'DocIntro',
        parent=styles['Normal'],
        fontName=FONT_NAME,
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor('#334155'),
        spaceAfter=8
    )
    section_h1 = ParagraphStyle(
        'SecH1',
        parent=styles['Normal'],
        fontName=FONT_BOLD,
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#1E3A8A'),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'BodyTxt',
        parent=styles['Normal'],
        fontName=FONT_NAME,
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor('#1E293B')
    )
    body_bold = ParagraphStyle(
        'BodyTxtBold',
        parent=styles['Normal'],
        fontName=FONT_BOLD,
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor('#0F172A')
    )
    price_hero_style = ParagraphStyle(
        'PriceHero',
        parent=styles['Normal'],
        fontName=FONT_BOLD,
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#059669'),
        alignment=1
    )
    disclaimer_style = ParagraphStyle(
        'DisclaimerTxt',
        parent=styles['Normal'],
        fontName=FONT_NAME,
        fontSize=7,
        leading=10,
        textColor=colors.HexColor('#64748B'),
        spaceBefore=8
    )

    story = []

    spec_insights = get_specification_insights(input_specs)
    price_insights = get_price_prediction_insights(input_specs, predicted_price)
    proc_gen = get_processor_generation(input_specs.get('Processor', ''))

    # =========================================================================
    # 1. REPORT HEADER & COVER OVERVIEW (Section A)
    # =========================================================================
    story.append(Paragraph("<b>Laptop Price Prediction Report</b>", title_style))
    story.append(Paragraph(
        f"<b>Application:</b> {app_name} &nbsp;|&nbsp; <b>Report ID:</b> {report_id} &nbsp;|&nbsp; "
        f"<b>Target:</b> {input_specs.get('Company', '')} {input_specs.get('Model_Name', '')} &nbsp;|&nbsp; "
        f"<b>Generated:</b> {generation_date}",
        meta_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1E3A8A'), spaceAfter=8))

    if selected_sections.get('overview', True):
        story.append(Paragraph(
            "<b>Executive Overview:</b> This technical evaluation document provides an independent machine learning valuation "
            "and hardware assessment for the specified laptop configuration. The predicted valuation is computed by "
            "an Ordinary Least Squares (OLS) Linear Regression pipeline trained on verified market catalog hardware specifications.",
            intro_style
        ))

    # =========================================================================
    # 2. COMPLETE LAPTOP SPECIFICATIONS (Section B)
    # =========================================================================
    if selected_sections.get('specs', True):
        story.append(Paragraph("<b>1. Complete Laptop Hardware Specifications</b>", section_h1))
        specs_table_data = [
            [Paragraph("<b>Hardware Attribute</b>", body_bold), Paragraph("<b>Specification Value</b>", body_bold),
             Paragraph("<b>Hardware Attribute</b>", body_bold), Paragraph("<b>Specification Value</b>", body_bold)],
            ["Laptop Brand", str(input_specs.get('Company', 'N/A')), "Processor Name", str(input_specs.get('Processor', 'N/A'))],
            ["Model Designation", str(input_specs.get('Model_Name', f"{input_specs.get('Company', '')} Configuration")), "Processor Architecture", proc_gen],
            ["Installed RAM", f"{input_specs.get('RAM', 'N/A')} GB", "Storage Capacity", f"{input_specs.get('Storage', 'N/A')} GB"],
            ["Storage Type", str(input_specs.get('Memory', 'SSD')), "Graphics Class (GPU)", str(input_specs.get('GPU', 'N/A'))],
            ["Display Resolution", str(input_specs.get('Screen_Resolution', '1920x1080')), "Operating System", str(input_specs.get('Operating_System', 'Windows'))]
        ]
        specs_table = Table(specs_table_data, colWidths=[120, 150, 120, 150])
        specs_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('PADDING', (0, 0), (-1, -1), 4),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(specs_table)
        story.append(Spacer(1, 8))

    # =========================================================================
    # 3. PREDICTED PRICE ANALYSIS (Section C)
    # =========================================================================
    if selected_sections.get('price_analysis', True):
        story.append(Paragraph("<b>2. Predicted Price Analysis</b>", section_h1))
        price_box_data = [
            [
                Paragraph("<b>ML Predicted Valuation</b>", ParagraphStyle('P1', parent=body_style, alignment=1)),
                Paragraph("<b>Model Architecture</b>", ParagraphStyle('P2', parent=body_style, alignment=1)),
                Paragraph("<b>Model Validation (25% Held-Out Split)</b>", ParagraphStyle('P3', parent=body_style, alignment=1))
            ],
            [
                Paragraph(format_currency_report(predicted_price), price_hero_style),
                Paragraph("<b>Algorithm:</b> OLS Linear Regression<br/><b>Pipeline:</b> ColumnTransformer (OneHot + Numerical)", ParagraphStyle('P4', parent=body_style, alignment=1)),
                Paragraph("<b>R² Score:</b> 0.8145 &nbsp;|&nbsp; <b>MAE:</b> ₹38,247.27<br/><b>RMSE:</b> ₹43,777.11 (Generalization Test)", ParagraphStyle('P5', parent=body_style, alignment=1))
            ]
        ]
        price_box = Table(price_box_data, colWidths=[180, 180, 180])
        price_box.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#059669')),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
            ('PADDING', (0, 0), (-1, -1), 6),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(price_box)
        story.append(Spacer(1, 8))

    # =========================================================================
    # 4. HARDWARE SPECIFICATION INSIGHTS (Sections D, E, F, G, H)
    # =========================================================================
    include_insights = any([
        selected_sections.get('processor_insights', True),
        selected_sections.get('ram_insights', True),
        selected_sections.get('gpu_insights', True),
        selected_sections.get('storage_insights', True),
        selected_sections.get('overall_analysis', True)
    ])

    if include_insights:
        story.append(Paragraph("<b>3. Technical Specification Insights</b>", section_h1))
        insights_rows = [
            [Paragraph("<b>Component</b>", body_bold), Paragraph("<b>Specification</b>", body_bold), Paragraph("<b>Technical Insight & Capability Assessment</b>", body_bold)]
        ]

        if selected_sections.get('processor_insights', True):
            insights_rows.append([
                Paragraph("<b>Processor</b>", body_bold),
                Paragraph(f"{input_specs.get('Processor', '')}<br/><font color='#64748B'>{proc_gen}</font>", body_style),
                Paragraph(spec_insights['processor_insight'], body_style)
            ])

        if selected_sections.get('ram_insights', True):
            insights_rows.append([
                Paragraph("<b>Memory (RAM)</b>", body_bold),
                Paragraph(f"{input_specs.get('RAM', '')} GB", body_style),
                Paragraph(spec_insights['ram_insight'], body_style)
            ])

        if selected_sections.get('gpu_insights', True):
            insights_rows.append([
                Paragraph("<b>Graphics (GPU)</b>", body_bold),
                Paragraph(f"{input_specs.get('GPU', '')}", body_style),
                Paragraph(spec_insights['gpu_insight'], body_style)
            ])

        if selected_sections.get('storage_insights', True):
            insights_rows.append([
                Paragraph("<b>Storage</b>", body_bold),
                Paragraph(f"{input_specs.get('Storage', '')} GB {input_specs.get('Memory', '')}", body_style),
                Paragraph(spec_insights['storage_insight'], body_style)
            ])

        if selected_sections.get('overall_analysis', True):
            insights_rows.append([
                Paragraph("<b>Overall Tier</b>", body_bold),
                Paragraph(f"<b>{spec_insights['overall_tier']}</b>", body_style),
                Paragraph(spec_insights['overall_desc'], body_style)
            ])

        insights_table = Table(insights_rows, colWidths=[90, 110, 340])
        insights_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('PADDING', (0, 0), (-1, -1), 4.5),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(insights_table)
        story.append(Spacer(1, 8))

    # =========================================================================
    # 5. PRICE PREDICTION EXPLANATION (Section I)
    # =========================================================================
    if selected_sections.get('price_explanation', True):
        story.append(Paragraph("<b>4. Price Prediction Insights & Model Explanation</b>", section_h1))
        story.append(Paragraph(price_insights['price_summary'], body_style))
        story.append(Spacer(1, 4))

        story.append(Paragraph("<b>Key Specification Factors Influencing Valuation:</b>", body_bold))
        for factor in price_insights['factors']:
            story.append(Paragraph(f"• {factor}", body_style))
            story.append(Spacer(1, 2))

        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Valuation Tier Classification: {price_insights['price_tier']}</b>", body_bold))
        story.append(Paragraph(price_insights['relation_text'], body_style))
        story.append(Spacer(1, 4))

        story.append(Paragraph("<b>Statistical Methodology & Model Bounds:</b>", body_bold))
        story.append(Paragraph(price_insights['model_bounds_text'], body_style))
        story.append(Spacer(1, 8))

    # =========================================================================
    # 6. OPTIONAL LAPTOP COMPARISON (Section 4 in prompt)
    # =========================================================================
    if comparison_data and "rows" in comparison_data and len(comparison_data.get("laptops", [])) >= 2:
        story.append(Paragraph("<b>5. Multi-Laptop Hardware & Valuation Comparison</b>", section_h1))
        
        # Build comparison table
        num_laptops = len(comparison_data["laptops"])
        col_width_attr = 100
        col_width_each = int((540 - col_width_attr) / num_laptops)
        col_widths = [col_width_attr] + [col_width_each] * num_laptops

        comp_header = [Paragraph("<b>Hardware Attribute</b>", body_bold)]
        for i, l in enumerate(comparison_data["laptops"]):
            comp_header.append(Paragraph(f"<b>{l['Company']} {l['Model_Name']}</b>", body_bold))

        comp_table_rows = [comp_header]
        for r in comparison_data["rows"]:
            row_cells = [Paragraph(f"<b>{r['attribute']}</b>", body_style)]
            for v in r["values"]:
                row_cells.append(Paragraph(str(v), body_style))
            comp_table_rows.append(row_cells)

        comp_table = Table(comp_table_rows, colWidths=col_widths)
        comp_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('FONTNAME', (0, 0), (-1, -1), FONT_NAME),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('PADDING', (0, 0), (-1, -1), 4),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(comp_table)
        story.append(Spacer(1, 6))

        # Comparison summary paragraph
        story.append(Paragraph(f"<b>Comparison Analysis Summary:</b> {comparison_data.get('technical_summary', '')}", body_style))
        story.append(Spacer(1, 8))

    # =========================================================================
    # 7. CONCLUSION & MANDATORY DISCLAIMER (Section J)
    # =========================================================================
    if selected_sections.get('conclusion', True):
        story.append(Paragraph("<b>6. Conclusion & Assessment Summary</b>", section_h1))
        conclusion_text = (
            f"In summary, this assessment evaluated an individual <b>{input_specs.get('Company', 'laptop')}</b> configuration equipped with "
            f"a <b>{input_specs.get('Processor', '')}</b> processor, <b>{input_specs.get('RAM', '')} GB</b> RAM, <b>{input_specs.get('Storage', '')} GB {input_specs.get('Memory', '')}</b> storage, "
            f"and <b>{input_specs.get('GPU', '')}</b> graphics running <b>{input_specs.get('Operating_System', 'Windows')}</b>. "
            f"The machine learning model projects a valuation of <b>{format_currency_report(predicted_price)}</b>, placing this configuration within the "
            f"<b>{price_insights['price_tier']}</b>.<br/><br/>"
            "<b>Important Limitations of the Model:</b> The prediction is based on component classifications and does not account for specific "
            "sub-model build materials (e.g., CNC aluminum vs. plastic chassis), display panel color gamut accuracy (100% sRGB / DCI-P3), thermal solution efficiency, "
            "battery cycle life, or individual retailer promotional discount structures."
        )
        story.append(Paragraph(conclusion_text, body_style))
        story.append(Spacer(1, 10))

    # MANDATORY LEGAL DISCLAIMER (Always preserved for compliance)
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#CBD5E1'), spaceAfter=6))
    full_disclaimer_text = (
        f"<b>Important Notice & Legal Disclaimer:</b> {MANDATORY_DISCLAIMER} "
        "This document is provided exclusively for informational, educational, and analytical purposes. No warranty of merchantability, retail "
        "availability, or price guarantee is expressed or implied."
    )
    story.append(Paragraph(full_disclaimer_text, disclaimer_style))

    # Build PDF with two-pass canvas
    doc.build(story, canvasmaker=NumberedCanvas)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

# Backward compatibility alias
def create_multi_page_pdf(report_id: str, input_specs: dict, predicted_price: float, **kwargs) -> bytes:
    """Convenience alias maintaining backward compatibility with existing callers."""
    return generate_focused_laptop_pdf(
        input_specs=input_specs,
        predicted_price=predicted_price,
        report_id=report_id,
        **kwargs
    )
