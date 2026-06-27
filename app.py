"""
app.py
------
AI-Based Predictive Maintenance and Fouling Prediction System
for Shell-and-Tube Heat Exchangers.

Run with:  streamlit run app.py

Author: AI-HeatX Team
"""

from __future__ import annotations

import sys
import os
import warnings
import time
import io
from pathlib import Path
from typing import Optional

# ── path setup so src/ modules are importable ─────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

from utils import (
    FEATURE_COLS, TARGET_COL, DERIVED_COLS, CATEGORICAL_COLS,
    MODELS_DIR, DATA_DIR, FIGURES_DIR,
    derive_outputs, health_color, SEVERITY_COLORS, format_metric,
    logger,
)
from data_loader import DataLoader
from preprocessing import Preprocessor
from train_model import ModelTrainer
from evaluate import Evaluator
from predict import Predictor

# ──────────────────────────────────────────────────────────────────────────────
# Streamlit page config
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI HeatX — Fouling Prediction System",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "AI-Based Predictive Maintenance System for Shell-and-Tube Heat Exchangers",
    },
)

# ──────────────────────────────────────────────────────────────────────────────
# CSS — dark / light mode theming
# ──────────────────────────────────────────────────────────────────────────────

DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg-primary: #0f172a;
    --bg-secondary: #1e293b;
    --bg-card: #1e293b;
    --border: #334155;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent: #38bdf8;
    --accent2: #818cf8;
    --success: #22c55e;
    --warning: #f59e0b;
    --danger: #ef4444;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.stApp { background-color: var(--bg-primary); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* Cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 32px rgba(56,189,248,0.15);
}
.metric-card .card-value {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-card .card-label {
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Gauge / result cards */
.result-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 24px;
    margin: 8px 0;
    animation: fadeInUp 0.4s ease;
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* Severity badges */
.badge-low      { background: #14532d; color: #22c55e; padding: 4px 12px; border-radius: 99px; font-weight: 600; }
.badge-medium   { background: #451a03; color: #f59e0b; padding: 4px 12px; border-radius: 99px; font-weight: 600; }
.badge-high     { background: #431407; color: #f97316; padding: 4px 12px; border-radius: 99px; font-weight: 600; }
.badge-critical { background: #450a0a; color: #ef4444; padding: 4px 12px; border-radius: 99px; font-weight: 600; }

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 24px;
    padding: 40px 48px;
    text-align: center;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(56,189,248,0.06) 0%, transparent 60%);
    animation: pulse 6s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 0.6; }
    50%       { transform: scale(1.1); opacity: 1; }
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #38bdf8, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 1.05rem;
}

/* Section headers */
.section-header {
    font-size: 1.4rem;
    font-weight: 600;
    color: #38bdf8;
    border-left: 4px solid #38bdf8;
    padding-left: 14px;
    margin: 24px 0 16px 0;
}

/* Tables */
.dataframe thead th { background-color: #1e293b !important; color: #38bdf8 !important; }
.dataframe tbody tr:hover { background-color: #243044 !important; }

/* Inputs */
.stNumberInput input, .stTextInput input {
    background-color: #1e293b !important;
    border-color: #334155 !important;
    color: #f1f5f9 !important;
    border-radius: 10px !important;
}
.stSelectbox select {
    background-color: #1e293b !important;
    color: #f1f5f9 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #38bdf8, #818cf8) !important;
    color: #0f172a !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    padding: 12px 28px !important;
    font-size: 1rem !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(56,189,248,0.35) !important;
}

/* Progress bar color */
.stProgress > div > div > div > div { background: linear-gradient(90deg, #38bdf8, #22c55e) !important; }

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #94a3b8;
    border-bottom: 2px solid transparent;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}

/* Tooltip helper */
.tooltip-text { color: #94a3b8; font-size: 0.8rem; }

/* Success / warning / error containers */
.stSuccess { background-color: #14532d20 !important; border-left: 4px solid #22c55e !important; }
.stWarning { background-color: #45260320 !important; border-left: 4px solid #f59e0b !important; }
.stError   { background-color: #450a0a20 !important; border-left: 4px solid #ef4444 !important; }

/* Divider */
hr { border-color: #334155 !important; margin: 16px 0 !important; }
</style>
"""

LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.hero-title {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(135deg, #0369a1, #4f46e5, #7c3aed);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.section-header {
    font-size: 1.4rem; font-weight: 600; color: #0369a1;
    border-left: 4px solid #0369a1; padding-left: 14px; margin: 24px 0 16px 0;
}
.metric-card {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 16px;
    padding: 20px 24px; text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-4px); box-shadow: 0 12px 32px rgba(3,105,161,0.1); }
.metric-card .card-value {
    font-size: 2.2rem; font-weight: 700;
    background: linear-gradient(135deg, #0369a1, #4f46e5);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.metric-card .card-label { font-size: 0.85rem; color: #64748b; margin-top: 4px; text-transform: uppercase; }
.stButton > button {
    background: linear-gradient(135deg, #0369a1, #4f46e5) !important;
    color: white !important; border: none !important; border-radius: 12px !important;
    font-weight: 700 !important; padding: 12px 28px !important;
}
</style>
"""

# ──────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ──────────────────────────────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "dark_mode": True,
        "model_trained": False,
        "trainer": None,
        "preprocessor": None,
        "y_test": None,
        "X_test_scaled": None,
        "training_results_df": None,
        "df_raw": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

# ──────────────────────────────────────────────────────────────────────────────
# Apply theme
# ──────────────────────────────────────────────────────────────────────────────

st.markdown(DARK_CSS if st.session_state["dark_mode"] else LIGHT_CSS, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Helper: plotly dark/light template
# ──────────────────────────────────────────────────────────────────────────────

def _plotly_template() -> str:
    return "plotly_dark" if st.session_state["dark_mode"] else "plotly_white"


def _plotly_bg() -> str:
    return "#0f172a" if st.session_state["dark_mode"] else "#ffffff"


def _plotly_card_bg() -> str:
    return "#1e293b" if st.session_state["dark_mode"] else "#f8fafc"


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def build_sidebar() -> str:
    """Build the sidebar navigation and settings.

    Returns:
        str: Selected page name.
    """
    with st.sidebar:
        st.markdown(
            """
            <div style='text-align:center; padding: 16px 0 8px 0;'>
                <div style='font-size:3rem;'>🔥</div>
                <div style='font-size:1.1rem; font-weight:700; color:#38bdf8;'>AI-HeatX</div>
                <div style='font-size:0.75rem; color:#64748b;'>Predictive Maintenance System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        pages = {
            "🏠  Home": "Home",
            "📊  Dataset Overview": "Dataset Overview",
            "📈  Exploratory Data Analysis": "EDA",
            "🤖  Train Model": "Train Model",
            "🔮  Prediction": "Prediction",
            "📦  Batch Prediction": "Batch Prediction",
            "📉  Model Performance": "Model Performance",
            "ℹ️  About": "About",
        }

        selected = st.radio(
            "Navigation",
            list(pages.keys()),
            label_visibility="collapsed",
        )

        st.divider()

        # Theme toggle
        dark = st.toggle("🌙  Dark Mode", value=st.session_state["dark_mode"])
        if dark != st.session_state["dark_mode"]:
            st.session_state["dark_mode"] = dark
            st.rerun()

        st.divider()
        st.markdown(
            "<div style='font-size:0.75rem; color:#64748b; text-align:center;'>"
            "B.Tech Final Year Project<br/>Chemical Engineering + AI<br/>"
            "v1.0.0</div>",
            unsafe_allow_html=True,
        )

    return pages[selected]


# ──────────────────────────────────────────────────────────────────────────────
# Reusable UI components
# ──────────────────────────────────────────────────────────────────────────────

def metric_card(label: str, value: str, icon: str = "") -> None:
    """Render an HTML metric card.

    Args:
        label: Card label text.
        value: Card value text.
        icon: Optional emoji icon.
    """
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="font-size:1.8rem;">{icon}</div>
            <div class="card-value">{value}</div>
            <div class="card-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str) -> None:
    """Render a styled section header.

    Args:
        title: Section title text.
    """
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def severity_badge(severity: str) -> str:
    """Return HTML badge for fouling severity.

    Args:
        severity: Severity label.

    Returns:
        str: HTML badge string.
    """
    cls = severity.lower()
    return f'<span class="badge-{cls}">{severity}</span>'


def gauge_chart(value: float, title: str, min_val: float = 0, max_val: float = 100) -> go.Figure:
    """Build a Plotly gauge chart.

    Args:
        value: Current value to display.
        title: Chart title.
        min_val: Minimum gauge value.
        max_val: Maximum gauge value.

    Returns:
        go.Figure: Plotly figure.
    """
    pct = (value - min_val) / (max_val - min_val)
    color = health_color(value if max_val == 100 else pct * 100)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title={"text": title, "font": {"size": 16, "color": "#e2e8f0"}},
        number={"suffix": "%" if max_val == 100 else "", "font": {"size": 28, "color": "#f1f5f9"}},
        gauge={
            "axis": {
                "range": [min_val, max_val],
                "tickcolor": "#94a3b8",
                "tickfont": {"color": "#94a3b8"},
            },
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "#1e293b",
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 40], "color": "#450a0a"},
                {"range": [40, 60], "color": "#431407"},
                {"range": [60, 80], "color": "#451a03"},
                {"range": [80, 100], "color": "#14532d"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.75,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor=_plotly_bg(),
        plot_bgcolor=_plotly_card_bg(),
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=260,
        font={"color": "#e2e8f0"},
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Data loading (cached)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_data() -> pd.DataFrame:
    """Load dataset with Streamlit caching.

    Returns:
        pd.DataFrame: Raw dataset.
    """
    loader = DataLoader()
    return loader.load()


# ──────────────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────────────

# ── Home ──────────────────────────────────────────────────────────────────────

def page_home() -> None:
    """Render the Home page."""
    st.markdown(
        """
        <div class="hero-header">
            <div style="font-size:3.5rem; margin-bottom:12px;">🔥</div>
            <div class="hero-title">AI-Based Predictive Maintenance System</div>
            <div class="hero-subtitle">
                Shell-and-Tube Heat Exchanger Fouling Prediction &amp; Health Monitoring
            </div>
            <div style="margin-top:16px; color:#64748b; font-size:0.9rem;">
                B.Tech Final Year Project · Chemical Engineering · Machine Learning
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Key stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Dataset Rows", "10,000", "📋")
    with col2:
        metric_card("ML Models", "7", "🤖")
    with col3:
        metric_card("Input Features", "15+", "⚙️")
    with col4:
        metric_card("Predicted Outputs", "6", "🎯")

    st.markdown("<br/>", unsafe_allow_html=True)
    section_header("📌 System Overview")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="result-card">
            <h4 style="color:#38bdf8;">🎯 What This System Does</h4>
            <ul style="color:#cbd5e1; line-height:1.8;">
                <li>Predicts <b>Fouling Factor Rf</b> using ML models</li>
                <li>Estimates <b>Equipment Health %</b> in real-time</li>
                <li>Classifies <b>Fouling Severity</b> (Low → Critical)</li>
                <li>Recommends <b>Maintenance Actions</b> automatically</li>
                <li>Estimates <b>Remaining Useful Life</b> in days</li>
                <li>Supports <b>Batch CSV</b> upload &amp; export</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown(
            """
            <div class="result-card">
            <h4 style="color:#818cf8;">🛠️ Technology Stack</h4>
            <ul style="color:#cbd5e1; line-height:1.8;">
                <li><b>Frontend:</b> Streamlit (Python)</li>
                <li><b>ML:</b> Scikit-learn, XGBoost</li>
                <li><b>Explainability:</b> SHAP, Permutation Importance</li>
                <li><b>Visualisation:</b> Plotly, Matplotlib, Seaborn</li>
                <li><b>Data:</b> Pandas, NumPy</li>
                <li><b>Persistence:</b> Joblib (.pkl)</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_header("🔄 Workflow")
    steps = [
        ("1", "Load Dataset", "10,000 rows of ASPEN-simulated HX data"),
        ("2", "Preprocess", "Clean, engineer features, scale, split 80/20"),
        ("3", "Train Models", "Compare 7 ML algorithms, auto-select best"),
        ("4", "Predict", "Enter inputs → get full health assessment"),
        ("5", "Analyse", "SHAP, feature importance, residuals"),
        ("6", "Export", "Download CSV reports or PDF summary"),
    ]
    cols = st.columns(6)
    for i, (num, title, desc) in enumerate(steps):
        with cols[i]:
            st.markdown(
                f"""
                <div style="background:#1e293b; border:1px solid #334155; border-radius:14px;
                            padding:16px; text-align:center; height:130px;">
                    <div style="font-size:1.6rem; font-weight:700; color:#38bdf8;">{num}</div>
                    <div style="font-weight:600; font-size:0.95rem; margin:6px 0 4px;">{title}</div>
                    <div style="font-size:0.78rem; color:#94a3b8;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_header("🚀 Quick Start")
    st.info(
        "👈 Use the **sidebar** to navigate. Start with **Train Model** to fit the ML pipeline, "
        "then go to **Prediction** for live fouling assessment.",
        icon="💡",
    )


# ── Dataset Overview ──────────────────────────────────────────────────────────

def page_dataset_overview() -> None:
    """Render the Dataset Overview page."""
    section_header("📊 Dataset Overview")

    with st.spinner("Loading dataset …"):
        df = _load_data()
    st.session_state["df_raw"] = df

    loader = DataLoader()
    report = loader.validate(df)
    stats = loader.summary_stats(df)

    # Summary KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Total Rows", f"{df.shape[0]:,}", "📋")
    with col2:
        metric_card("Total Columns", str(df.shape[1]), "📊")
    with col3:
        metric_card("Missing Values", str(sum(v > 0 for v in report["missing"].values())), "❓")
    with col4:
        metric_card("Duplicate Rows", str(report["duplicates"]), "🔁")

    st.markdown("<br/>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Preview", "📈 Summary Stats", "🔍 Data Types", "⚠️ Missing Values"])

    with tab1:
        st.dataframe(df.head(100), use_container_width=True, height=400)
        st.caption(f"Showing first 100 of {len(df):,} rows.")

    with tab2:
        st.dataframe(stats, use_container_width=True)

    with tab3:
        dtype_df = pd.DataFrame({
            "Column": df.dtypes.index,
            "Data Type": df.dtypes.values.astype(str),
            "Non-Null Count": df.count().values,
            "Null Count": df.isnull().sum().values,
            "Null %": (df.isnull().mean() * 100).round(2).values,
        })
        st.dataframe(dtype_df, use_container_width=True)

    with tab4:
        missing_series = df.isnull().sum()
        if missing_series.sum() == 0:
            st.success("✅ No missing values detected in the dataset!", icon="✅")
        else:
            missing_df = missing_series[missing_series > 0].reset_index()
            missing_df.columns = ["Column", "Missing Count"]
            missing_df["Missing %"] = (missing_df["Missing Count"] / len(df) * 100).round(2)
            st.dataframe(missing_df, use_container_width=True)

    section_header("📦 Target Variable Distribution")
    col_l, col_r = st.columns(2)
    with col_l:
        fig = px.histogram(
            df, x=TARGET_COL, nbins=60,
            title="Fouling Factor Distribution",
            color_discrete_sequence=["#38bdf8"],
            template=_plotly_template(),
        )
        fig.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg())
        st.plotly_chart(fig, use_container_width=True)
    with col_r:
        counts = df["Fouling_Severity"].value_counts().reset_index()
        counts.columns = ["Severity", "Count"]
        fig2 = px.pie(
            counts, names="Severity", values="Count",
            title="Fouling Severity Distribution",
            color="Severity",
            color_discrete_map={
                "Low": "#22c55e", "Medium": "#f59e0b",
                "High": "#f97316", "Critical": "#ef4444",
            },
            template=_plotly_template(),
        )
        fig2.update_layout(paper_bgcolor=_plotly_bg())
        st.plotly_chart(fig2, use_container_width=True)

    # Download
    csv_bytes = df.to_csv(index=False).encode()
    st.download_button(
        "⬇️  Download Dataset CSV",
        csv_bytes,
        "heat_exchanger_dataset.csv",
        "text/csv",
    )


# ── EDA ───────────────────────────────────────────────────────────────────────

def page_eda() -> None:
    """Render the EDA page."""
    section_header("📈 Exploratory Data Analysis")

    with st.spinner("Loading dataset …"):
        df = _load_data()
    num_df = df.select_dtypes(include="number")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Distributions", "📦 Boxplots", "🔥 Correlation",
        "🔵 Scatter", "🎯 Target Analysis",
    ])

    with tab1:
        section_header("Feature Histograms")
        feat_cols = [c for c in FEATURE_COLS if c in df.columns]
        n_cols = 3
        rows = [feat_cols[i:i+n_cols] for i in range(0, len(feat_cols), n_cols)]
        for row in rows:
            cols = st.columns(n_cols)
            for col_widget, col_name in zip(cols, row):
                with col_widget:
                    fig = px.histogram(
                        df, x=col_name, nbins=40,
                        title=col_name.replace("_", " "),
                        color_discrete_sequence=["#38bdf8"],
                        template=_plotly_template(),
                    )
                    fig.update_layout(
                        paper_bgcolor=_plotly_bg(),
                        plot_bgcolor=_plotly_card_bg(),
                        height=280, margin={"l":20,"r":20,"t":40,"b":20},
                        showlegend=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)

    with tab2:
        section_header("Boxplots by Feature")
        selected_feat = st.selectbox(
            "Select feature for boxplot",
            [c for c in FEATURE_COLS if c in df.columns],
        )
        fig = px.box(
            df, x="Fouling_Severity", y=selected_feat,
            color="Fouling_Severity",
            color_discrete_map={
                "Low": "#22c55e", "Medium": "#f59e0b",
                "High": "#f97316", "Critical": "#ef4444",
            },
            title=f"{selected_feat} by Fouling Severity",
            template=_plotly_template(),
        )
        fig.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg())
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        section_header("Correlation Heatmap")
        corr = num_df.corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="Blues",
            zmin=-1, zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 8},
        ))
        fig.update_layout(
            title="Feature Correlation Matrix",
            paper_bgcolor=_plotly_bg(),
            plot_bgcolor=_plotly_card_bg(),
            height=700,
            xaxis={"tickangle": -45},
            template=_plotly_template(),
        )
        st.plotly_chart(fig, use_container_width=True)

        section_header("Top Correlations with Fouling Factor")
        target_corr = corr[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False).head(15)
        fig2 = px.bar(
            x=target_corr.index, y=target_corr.values,
            labels={"x": "Feature", "y": "Correlation"},
            color=target_corr.values,
            color_continuous_scale="RdBu_r",
            title="Feature Correlations with Fouling Factor Rf",
            template=_plotly_template(),
        )
        fig2.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg())
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        section_header("Scatter Plots")
        c1, c2 = st.columns(2)
        with c1:
            x_feat = st.selectbox("X-axis", FEATURE_COLS, index=0, key="scatter_x")
        with c2:
            y_feat = st.selectbox("Y-axis", FEATURE_COLS, index=7, key="scatter_y")

        fig = px.scatter(
            df.sample(min(3000, len(df))), x=x_feat, y=y_feat,
            color="Fouling_Severity",
            color_discrete_map={
                "Low": "#22c55e", "Medium": "#f59e0b",
                "High": "#f97316", "Critical": "#ef4444",
            },
            hover_data=[TARGET_COL, "Equipment_Health_percent"],
            title=f"{x_feat} vs {y_feat}",
            opacity=0.65,
            template=_plotly_template(),
        )
        fig.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=500)
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        section_header("Target Variable Deep-Dive")
        col_l, col_r = st.columns(2)
        with col_l:
            fig = px.violin(
                df, y=TARGET_COL, x="Fouling_Severity",
                color="Fouling_Severity",
                box=True,
                color_discrete_map={
                    "Low": "#22c55e", "Medium": "#f59e0b",
                    "High": "#f97316", "Critical": "#ef4444",
                },
                title="Fouling Factor Violin Plot by Severity",
                template=_plotly_template(),
            )
            fig.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg())
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            maint_counts = df["Maintenance_Status"].value_counts().reset_index()
            maint_counts.columns = ["Status", "Count"]
            fig2 = px.bar(
                maint_counts, x="Status", y="Count",
                color="Status",
                color_discrete_map={
                    "Healthy": "#22c55e", "Monitor": "#f59e0b",
                    "Schedule Cleaning": "#f97316", "Immediate Maintenance": "#ef4444",
                },
                title="Maintenance Status Distribution",
                template=_plotly_template(),
            )
            fig2.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg())
            st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.scatter(
            df.sample(min(2000, len(df))), x=TARGET_COL, y="Equipment_Health_percent",
            color="Fouling_Severity",
            color_discrete_map={
                "Low": "#22c55e", "Medium": "#f59e0b",
                "High": "#f97316", "Critical": "#ef4444",
            },
            title="Fouling Factor vs Equipment Health",
            opacity=0.6,
            template=_plotly_template(),
        )
        fig3.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=400)
        st.plotly_chart(fig3, use_container_width=True)


# ── Train Model ───────────────────────────────────────────────────────────────

def page_train_model() -> None:
    """Render the Train Model page."""
    section_header("🤖 Model Training")

    st.markdown(
        """
        <div class="result-card">
        <p style="color:#cbd5e1;">
        Click <b>Train Models</b> to run the complete ML pipeline:
        load → clean → engineer features → scale → train 7 models → evaluate → save best.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["model_trained"]:
        st.success("✅ Model already trained! You can retrain below.", icon="✅")

    if st.button("🚀 Train All Models", use_container_width=True):
        _run_training()

    if st.session_state["model_trained"] and st.session_state["training_results_df"] is not None:
        _show_training_results()


def _run_training() -> None:
    """Execute the full training pipeline with Streamlit progress indicators."""
    progress_bar = st.progress(0, text="Initialising …")
    status = st.empty()

    try:
        # Load
        status.info("📂 Loading dataset …")
        df = _load_data()
        progress_bar.progress(10, text="Dataset loaded")

        # Preprocess
        status.info("⚙️ Preprocessing data …")
        prep = Preprocessor(test_size=0.2, random_state=42)
        X_train, X_test, y_train, y_test = prep.fit_transform(df)
        progress_bar.progress(30, text="Preprocessing complete")

        # Train
        status.info("🤖 Training 7 ML models — this may take a minute …")
        trainer = ModelTrainer()
        results = trainer.train_all(
            X_train, X_test, y_train, y_test,
            feature_names=prep.feature_names,
        )
        progress_bar.progress(85, text="Training complete")

        # Save
        status.info("💾 Saving best model …")
        trainer.save_best_model()
        prep.save_scaler()
        trainer.save_results_json()

        # Save feature names for predictor
        joblib.dump(prep.feature_names, MODELS_DIR / "feature_names.pkl")

        progress_bar.progress(100, text="Done!")
        status.success(
            f"✅ Training complete! Best model: **{trainer.best_name}** "
            f"(R² = {results[trainer.best_name]['R2']:.4f})"
        )

        # Persist to session state
        st.session_state["model_trained"] = True
        st.session_state["trainer"] = trainer
        st.session_state["preprocessor"] = prep
        st.session_state["y_test"] = y_test
        st.session_state["X_test_scaled"] = X_test
        st.session_state["training_results_df"] = trainer.results_dataframe()

    except Exception as exc:
        progress_bar.empty()
        st.error(f"❌ Training failed: {exc}", icon="🚨")
        raise


def _show_training_results() -> None:
    """Display training results after successful training."""
    trainer: ModelTrainer = st.session_state["trainer"]
    results_df: pd.DataFrame = st.session_state["training_results_df"]

    section_header("📊 Training Results")
    st.dataframe(
        results_df.style.highlight_max(
            subset=["R²", "CV R² Mean"], color="#14532d"
        ).highlight_min(
            subset=["RMSE", "MAE"], color="#14532d"
        ),
        use_container_width=True,
    )

    section_header("🏆 Best Model")
    best = trainer.results[trainer.best_name]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Best Model", trainer.best_name.split()[0], "🥇")
    with c2:
        metric_card("R² Score", f"{best['R2']:.4f}", "📈")
    with c3:
        metric_card("RMSE", f"{best['RMSE']:.6f}", "📉")
    with c4:
        metric_card("CV R² Mean", f"{best['CV_R2_Mean']:.4f}", "🔄")

    section_header("📊 Model Comparison Charts")
    evaluator = Evaluator()
    fig = evaluator.plot_model_comparison(results_df)
    # Convert matplotlib to display inline
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#0f172a")
    buf.seek(0)
    st.image(buf, use_container_width=True)

    section_header("🔍 Best Model Diagnostics")
    y_test = st.session_state["y_test"]
    X_test = st.session_state["X_test_scaled"]
    y_pred = best["y_pred"]

    col_l, col_r = st.columns(2)
    with col_l:
        # Predicted vs actual
        fig2 = px.scatter(
            x=y_test, y=y_pred, opacity=0.4,
            labels={"x": "Actual Rf", "y": "Predicted Rf"},
            title=f"Predicted vs Actual — {trainer.best_name}",
            color_discrete_sequence=["#38bdf8"],
            template=_plotly_template(),
        )
        mn, mx = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
        fig2.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                  line={"color": "red", "dash": "dash"}, name="Perfect"))
        fig2.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=400)
        st.plotly_chart(fig2, use_container_width=True)

    with col_r:
        residuals = y_test - y_pred
        fig3 = px.histogram(
            x=residuals, nbins=60,
            labels={"x": "Residual"},
            title="Residual Distribution",
            color_discrete_sequence=["#f97316"],
            template=_plotly_template(),
        )
        fig3.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=400)
        st.plotly_chart(fig3, use_container_width=True)


# ── Prediction ────────────────────────────────────────────────────────────────

def page_prediction() -> None:
    """Render the single-sample Prediction page."""
    section_header("🔮 Real-Time Fouling Prediction")

    if not (MODELS_DIR / "trained_model.pkl").exists():
        st.warning("⚠️  No trained model found. Please go to **Train Model** first.", icon="⚠️")
        return

    st.markdown(
        """
        <div class="result-card">
            <p style="color:#cbd5e1;">Enter the operating parameters of your heat exchanger below.
            The AI will predict the fouling factor and generate a complete health report.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Input form ────────────────────────────────────────────────────────────
    with st.form("prediction_form"):
        section_header("🌡️ Temperature & Flow Parameters")
        col1, col2, col3 = st.columns(3)
        with col1:
            hot_in = st.number_input("Hot Inlet Temperature (°C)", value=200.0, min_value=150.0, max_value=250.0, step=0.1, help="Hot stream inlet temperature in °C")
            cold_in = st.number_input("Cold Inlet Temperature (°C)", value=38.0, min_value=25.0, max_value=60.0, step=0.1, help="Cold stream inlet temperature in °C")
        with col2:
            hot_flow = st.number_input("Hot Mass Flow (kg/hr)", value=10000.0, min_value=5000.0, max_value=15000.0, step=10.0, help="Hot side mass flow rate")
            cold_flow = st.number_input("Cold Mass Flow (kg/hr)", value=10000.0, min_value=5000.0, max_value=15000.0, step=10.0, help="Cold side mass flow rate")
        with col3:
            hot_p = st.number_input("Hot Pressure (bar)", value=5.0, min_value=4.5, max_value=5.5, step=0.01, help="Hot side operating pressure")
            cold_p = st.number_input("Cold Pressure (bar)", value=5.0, min_value=4.5, max_value=5.5, step=0.01, help="Cold side operating pressure")

        section_header("🔥 Heat Transfer Parameters")
        col4, col5, col6 = st.columns(3)
        with col4:
            heat_duty = st.number_input("Heat Duty (kW)", value=450.0, min_value=300.0, max_value=600.0, step=1.0, help="Total heat transfer rate in kW")
            overall_u = st.number_input("Overall U (W/m²·K)", value=33.0, min_value=20.0, max_value=50.0, step=0.1, help="Overall heat transfer coefficient")
        with col5:
            lmtd = st.number_input("LMTD (°C)", value=100.0, min_value=80.0, max_value=120.0, step=0.1, help="Log Mean Temperature Difference")
            fmtd = st.number_input("FMTD (°C)", value=92.0, min_value=75.0, max_value=115.0, step=0.1, help="Fouled Mean Temperature Difference")
        with col6:
            dp_hot = st.number_input("ΔP Hot (bar)", value=0.011, min_value=0.005, max_value=0.02, step=0.0001, format="%.5f", help="Hot side pressure drop")
            dp_cold = st.number_input("ΔP Cold (bar)", value=0.047, min_value=0.025, max_value=0.08, step=0.001, format="%.5f", help="Cold side pressure drop")

        section_header("📐 Area & Effectiveness")
        col7, col8, col9 = st.columns(3)
        with col7:
            clean_area = st.number_input("Clean Area (m²)", value=146.828, min_value=140.0, max_value=155.0, step=0.001, format="%.3f", help="Heat transfer area when clean")
        with col8:
            dirty_area = st.number_input("Dirty Area (m²)", value=149.5, min_value=145.0, max_value=155.0, step=0.01, help="Effective heat transfer area when fouled")
        with col9:
            effectiveness = st.number_input("Heat Exchanger Effectiveness", value=0.80, min_value=0.65, max_value=0.95, step=0.001, format="%.3f", help="Dimensionless HX effectiveness")

        submitted = st.form_submit_button("🔮 Predict Fouling & Health", use_container_width=True)

    if submitted:
        input_data = {
            "Hot_Inlet_Temperature_C": hot_in,
            "Cold_Inlet_Temperature_C": cold_in,
            "Hot_Mass_Flow_kg_hr": hot_flow,
            "Cold_Mass_Flow_kg_hr": cold_flow,
            "Hot_Pressure_bar": hot_p,
            "Cold_Pressure_bar": cold_p,
            "Heat_Duty_kW": heat_duty,
            "Overall_U_W_m2K": overall_u,
            "LMTD_C": lmtd,
            "FMTD_C": fmtd,
            "DeltaP_Hot_bar": dp_hot,
            "DeltaP_Cold_bar": dp_cold,
            "Clean_Area_m2": clean_area,
            "Dirty_Area_m2": dirty_area,
            "Heat_Exchanger_Effectiveness": effectiveness,
        }

        with st.spinner("🔮 Running AI prediction …"):
            try:
                predictor = Predictor()
                # Load feature names if available
                fn_path = MODELS_DIR / "feature_names.pkl"
                if fn_path.exists():
                    predictor.feature_names = joblib.load(fn_path)
                predictor.load()
                result = predictor.predict_single(input_data)
                _show_prediction_results(result)
            except Exception as exc:
                st.error(f"❌ Prediction error: {exc}", icon="🚨")


def _show_prediction_results(result: dict) -> None:
    """Render the prediction output cards and gauges.

    Args:
        result: Dictionary of prediction outputs from derive_outputs().
    """
    st.markdown("---")
    section_header("📊 Prediction Results")

    health = result["Equipment_Health_percent"]
    severity = result["Fouling_Severity"]
    rf = result["Fouling_Factor_Rf"]
    rul = result["Remaining_Useful_Life_days"]

    # Top KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Fouling Factor Rf", f"{rf:.7f}", "🌡️")
    with c2:
        metric_card("Equipment Health", f"{health:.1f}%", "❤️")
    with c3:
        metric_card("RUL (days)", str(rul), "📅")
    with c4:
        metric_card("Maintenance", result["Maintenance_Status"][:12], "🔧")
    with c5:
        metric_card("Recommendation", result["Cleaning_Recommendation"][:12], "📋")

    st.markdown("<br/>", unsafe_allow_html=True)

    # Gauge + details
    col_gauge, col_detail = st.columns([1, 1])
    with col_gauge:
        fig = gauge_chart(health, "Equipment Health %")
        st.plotly_chart(fig, use_container_width=True)

    with col_detail:
        color = SEVERITY_COLORS.get(severity, "#94a3b8")
        rul_bar = min(rul / 200, 1.0)
        st.markdown(
            f"""
            <div class="result-card" style="height:100%; padding:28px;">
                <h4 style="color:#38bdf8; margin-bottom:16px;">📋 Health Assessment</h4>
                <table style="width:100%; color:#cbd5e1; border-collapse:collapse;">
                <tr style="border-bottom:1px solid #334155;">
                    <td style="padding:8px 0; color:#94a3b8;">Fouling Factor Rf</td>
                    <td style="padding:8px 0; font-weight:600; color:#f1f5f9;">{rf:.7f} m²·K/W</td>
                </tr>
                <tr style="border-bottom:1px solid #334155;">
                    <td style="padding:8px 0; color:#94a3b8;">Equipment Health</td>
                    <td style="padding:8px 0; font-weight:600; color:{color};">{health:.1f}%</td>
                </tr>
                <tr style="border-bottom:1px solid #334155;">
                    <td style="padding:8px 0; color:#94a3b8;">Fouling Severity</td>
                    <td style="padding:8px 0;">{severity_badge(severity)}</td>
                </tr>
                <tr style="border-bottom:1px solid #334155;">
                    <td style="padding:8px 0; color:#94a3b8;">Maintenance Status</td>
                    <td style="padding:8px 0; font-weight:600; color:#f1f5f9;">{result['Maintenance_Status']}</td>
                </tr>
                <tr style="border-bottom:1px solid #334155;">
                    <td style="padding:8px 0; color:#94a3b8;">Cleaning Action</td>
                    <td style="padding:8px 0; font-weight:600; color:#f1f5f9;">{result['Cleaning_Recommendation']}</td>
                </tr>
                <tr>
                    <td style="padding:8px 0; color:#94a3b8;">Remaining Useful Life</td>
                    <td style="padding:8px 0; font-weight:600; color:#f1f5f9;">{rul} days</td>
                </tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # RUL progress bar
    st.markdown(f"**Remaining Useful Life: {rul} / 200 days**")
    st.progress(min(rul / 200, 1.0))

    # Severity-based alert
    if severity == "Critical":
        st.error("🚨 **CRITICAL**: Immediate maintenance required! Schedule shutdown ASAP.", icon="🚨")
    elif severity == "High":
        st.warning("⚠️  **HIGH FOULING**: Schedule cleaning within 7 days.", icon="⚠️")
    elif severity == "Medium":
        st.info("ℹ️  **MEDIUM FOULING**: Continue monitoring. Inspect at next opportunity.", icon="ℹ️")
    else:
        st.success("✅ **LOW FOULING**: Equipment healthy. No action required.", icon="✅")

    # Download result
    result_df = pd.DataFrame([result])
    st.download_button(
        "⬇️  Download Prediction Report (CSV)",
        result_df.to_csv(index=False).encode(),
        "prediction_result.csv",
        "text/csv",
    )

    # PDF export
    try:
        pdf_bytes = _generate_pdf_report(result)
        st.download_button(
            "📄  Download PDF Report",
            pdf_bytes,
            "heatx_prediction_report.pdf",
            "application/pdf",
        )
    except Exception:
        pass  # PDF generation optional


def _generate_pdf_report(result: dict) -> bytes:
    """Generate a simple PDF prediction report.

    Args:
        result: Prediction result dictionary.

    Returns:
        bytes: PDF file bytes.
    """
    from fpdf import FPDF
    import datetime

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", size=16)
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(0, 12, "AI-HeatX Prediction Report", ln=True, align="C")
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
    pdf.ln(8)

    pdf.set_font("Helvetica", "B", size=12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, "Shell-and-Tube Heat Exchanger — Health Assessment", ln=True)
    pdf.set_font("Helvetica", size=10)
    pdf.ln(4)

    rows = [
        ("Fouling Factor Rf", f"{result['Fouling_Factor_Rf']:.7f} m²·K/W"),
        ("Equipment Health", f"{result['Equipment_Health_percent']:.1f}%"),
        ("Fouling Severity", result["Fouling_Severity"]),
        ("Maintenance Status", result["Maintenance_Status"]),
        ("Cleaning Recommendation", result["Cleaning_Recommendation"]),
        ("Remaining Useful Life", f"{result['Remaining_Useful_Life_days']} days"),
    ]
    for label, value in rows:
        pdf.set_font("Helvetica", "B", size=10)
        pdf.cell(80, 8, label + ":", border=0)
        pdf.set_font("Helvetica", size=10)
        pdf.cell(0, 8, value, border=0, ln=True)

    pdf.ln(10)
    pdf.set_font("Helvetica", "I", size=9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 6,
        "This report was generated by the AI-Based Predictive Maintenance System for "
        "Shell-and-Tube Heat Exchangers. For academic and industrial planning purposes only."
    )
    return bytes(pdf.output())


# ── Batch Prediction ──────────────────────────────────────────────────────────

def page_batch_prediction() -> None:
    """Render the Batch Prediction page."""
    section_header("📦 Batch Prediction")

    if not (MODELS_DIR / "trained_model.pkl").exists():
        st.warning("⚠️  No trained model found. Please go to **Train Model** first.", icon="⚠️")
        return

    st.markdown(
        """
        <div class="result-card">
            <p style="color:#cbd5e1;">Upload a CSV file with heat exchanger operating data.
            The system will predict fouling and health for every row, then let you download the results.</p>
            <p style="color:#64748b; font-size:0.85rem;">
            Required columns: Hot_Inlet_Temperature_C, Cold_Inlet_Temperature_C, Hot_Mass_Flow_kg_hr,
            Cold_Mass_Flow_kg_hr, Hot_Pressure_bar, Cold_Pressure_bar, Heat_Duty_kW,
            Overall_U_W_m2K, LMTD_C, FMTD_C, DeltaP_Hot_bar, DeltaP_Cold_bar,
            Clean_Area_m2, Dirty_Area_m2, Heat_Exchanger_Effectiveness
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            st.success(f"✅ Loaded {len(batch_df):,} rows × {batch_df.shape[1]} columns", icon="✅")
            st.dataframe(batch_df.head(20), use_container_width=True)

            if st.button("🚀 Run Batch Prediction", use_container_width=True):
                with st.spinner("Processing batch …"):
                    predictor = Predictor()
                    fn_path = MODELS_DIR / "feature_names.pkl"
                    if fn_path.exists():
                        predictor.feature_names = joblib.load(fn_path)
                    predictor.load()
                    results_df = predictor.predict_batch(batch_df)

                st.success(f"✅ Predicted {len(results_df):,} samples!", icon="✅")
                st.dataframe(results_df, use_container_width=True, height=400)

                # Summary stats for batch
                pred_col = "Predicted_Fouling_Factor_Rf"
                if pred_col in results_df.columns:
                    section_header("📊 Batch Summary")
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        metric_card("Mean Rf", f"{results_df[pred_col].mean():.7f}", "📊")
                    with c2:
                        metric_card("Max Rf", f"{results_df[pred_col].max():.7f}", "⬆️")
                    with c3:
                        metric_card("Min Rf", f"{results_df[pred_col].min():.7f}", "⬇️")
                    with c4:
                        metric_card("Critical Count",
                                    str((results_df.get("Predicted_Fouling_Severity") == "Critical").sum()),
                                    "🚨")

                    if "Predicted_Fouling_Severity" in results_df.columns:
                        sev_counts = results_df["Predicted_Fouling_Severity"].value_counts().reset_index()
                        sev_counts.columns = ["Severity", "Count"]
                        fig = px.pie(
                            sev_counts, names="Severity", values="Count",
                            title="Batch — Severity Distribution",
                            color="Severity",
                            color_discrete_map={
                                "Low": "#22c55e", "Medium": "#f59e0b",
                                "High": "#f97316", "Critical": "#ef4444",
                            },
                            template=_plotly_template(),
                        )
                        fig.update_layout(paper_bgcolor=_plotly_bg())
                        st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "⬇️  Download Results CSV",
                    results_df.to_csv(index=False).encode(),
                    "batch_predictions.csv",
                    "text/csv",
                )

        except Exception as exc:
            st.error(f"❌ Error: {exc}", icon="🚨")


# ── Model Performance ─────────────────────────────────────────────────────────

def page_model_performance() -> None:
    """Render the Model Performance page."""
    section_header("📉 Model Performance Analysis")

    # Load from session or from disk JSON
    results_df: Optional[pd.DataFrame] = st.session_state.get("training_results_df")
    trainer: Optional[ModelTrainer] = st.session_state.get("trainer")

    results_json_path = MODELS_DIR / "results.json"
    if results_df is None and results_json_path.exists():
        import json
        with open(results_json_path) as f:
            data = json.load(f)
        rows = []
        for name, info in data.items():
            rows.append({
                "Model": name,
                "R²": info.get("R2", 0),
                "RMSE": info.get("RMSE", 0),
                "MAE": info.get("MAE", 0),
                "MSE": info.get("MSE", 0),
                "CV R² Mean": info.get("CV_R2_Mean", 0),
                "CV R² Std": info.get("CV_R2_Std", 0),
                "Train Time (s)": info.get("Train_Time_s", 0),
                "Pred Time (ms)": info.get("Pred_Time_ms", 0),
                "Best": "",
            })
        results_df = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
        if not results_df.empty:
            results_df.loc[0, "Best"] = "✅"

    if results_df is None or results_df.empty:
        st.warning("⚠️  No model results found. Please train the models first.", icon="⚠️")
        return

    section_header("📊 All Models Comparison Table")
    st.dataframe(
        results_df.style
        .highlight_max(subset=["R²", "CV R² Mean"], color="#14532d")
        .highlight_min(subset=["RMSE", "MAE"], color="#14532d")
        .format({
            "R²": "{:.4f}", "RMSE": "{:.8f}", "MAE": "{:.8f}",
            "MSE": "{:.10f}", "CV R² Mean": "{:.4f}", "CV R² Std": "{:.4f}",
            "Train Time (s)": "{:.2f}", "Pred Time (ms)": "{:.2f}",
        }),
        use_container_width=True,
    )

    section_header("📈 Visual Comparison")
    col_l, col_r = st.columns(2)
    with col_l:
        fig = px.bar(
            results_df, x="Model", y="R²",
            color="R²", color_continuous_scale="Viridis",
            title="R² Score by Model",
            template=_plotly_template(),
        )
        fig.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        fig2 = px.bar(
            results_df, x="Model", y="RMSE",
            color="RMSE", color_continuous_scale="Reds_r",
            title="RMSE by Model (lower is better)",
            template=_plotly_template(),
        )
        fig2.update_layout(paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), xaxis_tickangle=-30)
        st.plotly_chart(fig2, use_container_width=True)

    # Radar chart
    section_header("🕸️ Radar Chart — Multi-Metric Overview")
    if not results_df.empty:
        # Normalise metrics for radar
        r2_norm = results_df["R²"]
        rmse_norm = 1 - (results_df["RMSE"] / results_df["RMSE"].max())
        mae_norm = 1 - (results_df["MAE"] / results_df["MAE"].max())
        cv_norm = results_df["CV R² Mean"]
        speed_norm = 1 - (results_df["Train Time (s)"] / (results_df["Train Time (s)"].max() + 1e-9))

        categories = ["R²", "1−RMSE_norm", "1−MAE_norm", "CV R²", "Speed"]
        fig3 = go.Figure()
        for _, row in results_df.iterrows():
            idx = results_df.index[results_df["Model"] == row["Model"]][0]
            vals = [r2_norm.iloc[idx], rmse_norm.iloc[idx], mae_norm.iloc[idx],
                    cv_norm.iloc[idx], speed_norm.iloc[idx]]
            fig3.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=row["Model"],
                opacity=0.5,
            ))
        fig3.update_layout(
            polar={"radialaxis": {"visible": True, "range": [0, 1]}},
            showlegend=True,
            paper_bgcolor=_plotly_bg(),
            template=_plotly_template(),
            title="Multi-Metric Radar Comparison",
        )
        st.plotly_chart(fig3, use_container_width=True)

    # Feature importance (if trainer available)
    if trainer is not None:
        section_header("🌲 Feature Importance — Best Model")
        best_model = trainer.best_model
        feature_names = st.session_state["preprocessor"].feature_names

        if hasattr(best_model, "feature_importances_"):
            imp = best_model.feature_importances_
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": imp})
            imp_df = imp_df.sort_values("Importance", ascending=True).tail(20)
            fig4 = px.bar(
                imp_df, x="Importance", y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Plasma",
                title=f"Feature Importance — {trainer.best_name}",
                template=_plotly_template(),
            )
            fig4.update_layout(
                paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=550
            )
            st.plotly_chart(fig4, use_container_width=True)

        # Permutation importance
        section_header("🔀 Permutation Importance")
        X_test = st.session_state.get("X_test_scaled")
        y_test = st.session_state.get("y_test")
        if X_test is not None and y_test is not None:
            with st.spinner("Computing permutation importance …"):
                try:
                    from sklearn.inspection import permutation_importance
                    perm = permutation_importance(
                        best_model, X_test, y_test, n_repeats=8, random_state=42, n_jobs=-1
                    )
                    perm_df = pd.DataFrame({
                        "Feature": feature_names,
                        "Importance": perm.importances_mean,
                        "Std": perm.importances_std,
                    }).sort_values("Importance", ascending=True).tail(20)
                    fig5 = px.bar(
                        perm_df, x="Importance", y="Feature",
                        orientation="h",
                        error_x="Std",
                        color="Importance",
                        color_continuous_scale="Viridis",
                        title="Permutation Importance",
                        template=_plotly_template(),
                    )
                    fig5.update_layout(
                        paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=550
                    )
                    st.plotly_chart(fig5, use_container_width=True)
                except Exception as e:
                    st.warning(f"Permutation importance error: {e}")

        # SHAP
        section_header("🔬 SHAP Explainability")
        with st.spinner("Computing SHAP values …"):
            try:
                import shap
                X_sample = X_test[:300]
                try:
                    explainer = shap.TreeExplainer(best_model)
                    shap_values = explainer.shap_values(X_sample)
                except Exception:
                    explainer = shap.KernelExplainer(
                        best_model.predict, shap.sample(X_sample, 50)
                    )
                    shap_values = explainer.shap_values(X_sample, nsamples=80)

                shap_df = pd.DataFrame(np.abs(shap_values), columns=feature_names)
                mean_shap = shap_df.mean().sort_values(ascending=True).tail(20)

                fig6 = px.bar(
                    x=mean_shap.values, y=mean_shap.index,
                    orientation="h",
                    labels={"x": "Mean |SHAP Value|", "y": "Feature"},
                    color=mean_shap.values,
                    color_continuous_scale="Sunset",
                    title="SHAP — Mean Absolute Feature Impact",
                    template=_plotly_template(),
                )
                fig6.update_layout(
                    paper_bgcolor=_plotly_bg(), plot_bgcolor=_plotly_card_bg(), height=550
                )
                st.plotly_chart(fig6, use_container_width=True)
                st.caption("SHAP values quantify how much each feature pushes the prediction above/below the baseline.")

            except Exception as e:
                st.warning(f"SHAP computation skipped: {e}")


# ── About ─────────────────────────────────────────────────────────────────────

def page_about() -> None:
    """Render the About page."""
    section_header("ℹ️ About This Project")

    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.markdown(
            """
            <div class="result-card">
            <h3 style="color:#38bdf8;">AI-Based Predictive Maintenance and Fouling Prediction System
            for Shell-and-Tube Heat Exchangers</h3>
            <p style="color:#cbd5e1; line-height:1.8;">
            This is a <b>B.Tech Final Year Project</b> in Chemical Engineering that integrates
            advanced Machine Learning techniques with industrial heat exchanger physics to create
            a real-time predictive maintenance platform.
            </p>
            <hr style="border-color:#334155;"/>
            <h4 style="color:#818cf8;">Project Objectives</h4>
            <ul style="color:#cbd5e1; line-height:1.9;">
                <li>Develop an ML pipeline to predict fouling factor (Rf) from operating data</li>
                <li>Classify fouling severity into actionable maintenance categories</li>
                <li>Estimate equipment health and remaining useful life</li>
                <li>Provide explainable AI insights via SHAP and feature importance</li>
                <li>Deliver a professional, interactive Streamlit dashboard</li>
            </ul>
            <hr style="border-color:#334155;"/>
            <h4 style="color:#22c55e;">Dataset</h4>
            <ul style="color:#cbd5e1; line-height:1.9;">
                <li>10,000 rows generated via ASPEN HYSYS simulation</li>
                <li>15 input features covering temperatures, flows, pressures, heat duty</li>
                <li>Target: Fouling Factor Rf (m²·K/W)</li>
                <li>Derived outputs: Health %, Severity, Maintenance Status, RUL</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_r:
        st.markdown(
            """
            <div class="result-card">
            <h4 style="color:#38bdf8;">🤖 ML Models</h4>
            <ul style="color:#cbd5e1; line-height:1.9; font-size:0.9rem;">
                <li>Linear Regression</li>
                <li>Decision Tree Regressor</li>
                <li>Random Forest ⭐</li>
                <li>Gradient Boosting</li>
                <li>XGBoost ⭐</li>
                <li>Support Vector Regressor</li>
                <li>Extra Trees Regressor</li>
            </ul>
            <hr style="border-color:#334155;"/>
            <h4 style="color:#818cf8;">📊 Metrics</h4>
            <ul style="color:#cbd5e1; line-height:1.9; font-size:0.9rem;">
                <li>R² Score</li>
                <li>RMSE</li>
                <li>MAE</li>
                <li>Cross-Validation R²</li>
                <li>Training Time</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_header("🏗️ Project Structure")
    st.code(
        """
HeatExchangerAI/
├── data/
│   └── dataset.csv              ← ASPEN-simulated HX data (10K rows)
├── models/
│   ├── trained_model.pkl        ← Best ML model (auto-selected)
│   ├── scaler.pkl               ← StandardScaler
│   ├── feature_names.pkl        ← Feature column list
│   └── results.json             ← Training metrics
├── outputs/
│   └── figures/                 ← EDA & evaluation plots
├── src/
│   ├── utils.py                 ← Shared utilities & constants
│   ├── data_loader.py           ← Dataset loading & validation
│   ├── preprocessing.py         ← Cleaning, FE, scaling, split
│   ├── train_model.py           ← 7-model training pipeline
│   ├── evaluate.py              ← Plots & SHAP analysis
│   └── predict.py               ← Inference engine
├── app.py                       ← Streamlit application
├── requirements.txt
└── README.md
        """,
        language="text",
    )

    section_header("🚀 How to Run")
    st.code(
        """
# 1. Clone / place project folder
cd HeatExchangerAI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch dashboard
streamlit run app.py
        """,
        language="bash",
    )

    st.markdown(
        """
        <div style="text-align:center; margin-top:40px; color:#64748b; font-size:0.85rem;">
        Built with ❤️ using Python · Streamlit · Scikit-learn · XGBoost · SHAP · Plotly
        </div>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main router
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Main application entry point."""
    page = build_sidebar()

    if page == "Home":
        page_home()
    elif page == "Dataset Overview":
        page_dataset_overview()
    elif page == "EDA":
        page_eda()
    elif page == "Train Model":
        page_train_model()
    elif page == "Prediction":
        page_prediction()
    elif page == "Batch Prediction":
        page_batch_prediction()
    elif page == "Model Performance":
        page_model_performance()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()
