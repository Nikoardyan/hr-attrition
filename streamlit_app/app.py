"""
Sentinel — HR Attrition Intelligence Platform
Enterprise Decision Support System powered by Machine Learning & SHAP Explainability.
"""
from datetime import datetime
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import textwrap as tw_pdf

API_URL = os.environ.get("API_URL", "http://localhost:8000")
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
MODEL_PATH = ROOT / "models" / "attrition_model_rf.joblib"
METRICS_PATH = ROOT / "models" / "metrics_rf.json"
DEFAULT_THRESHOLD = 0.28

LABELS = {
    "Age": "Usia", "BusinessTravel": "Perjalanan Dinas", "DailyRate": "Daily Rate",
    "Department": "Departemen", "DistanceFromHome": "Jarak dari Rumah", "Education": "Pendidikan",
    "EducationField": "Bidang Studi", "EnvironmentSatisfaction": "Kepuasan Lingkungan",
    "Gender": "Jenis Kelamin", "HourlyRate": "Hourly Rate", "JobInvolvement": "Keterlibatan Kerja",
    "JobLevel": "Level Jabatan", "JobRole": "Posisi", "JobSatisfaction": "Kepuasan Kerja",
    "MaritalStatus": "Status Pernikahan", "MonthlyIncome": "Gaji Bulanan", "MonthlyRate": "Monthly Rate",
    "NumCompaniesWorked": "Jumlah Perusahaan", "OverTime": "Lembur", "PercentSalaryHike": "Kenaikan Gaji",
    "PerformanceRating": "Rating Performa", "RelationshipSatisfaction": "Kepuasan Hubungan",
    "StockOptionLevel": "Opsi Saham", "TotalWorkingYears": "Total Pengalaman",
    "TrainingTimesLastYear": "Pelatihan", "WorkLifeBalance": "Work-Life Balance",
    "YearsAtCompany": "Lama di Perusahaan", "YearsInCurrentRole": "Lama di Posisi",
    "YearsSinceLastPromotion": "Sejak Promosi", "YearsWithCurrManager": "Lama dgn Manajer",
}


def _orig_of(name, num_cols, cat_cols):
    if name in num_cols:
        return name
    for c in cat_cols:
        if name.startswith(c + "_"):
            return c
    return name


@st.cache_resource
def load_standalone_artifacts():
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib
        import shap
        threshold = DEFAULT_THRESHOLD
        try:
            with open(METRICS_PATH) as f:
                threshold = float(json.load(f).get("best_threshold", DEFAULT_THRESHOLD))
        except Exception:
            pass
        model = joblib.load(MODEL_PATH)
        prep = model.named_steps["preprocessor"]
        rf = model.named_steps["rf"]
        num_cols = list(prep.transformers_[0][2])
        cat_cols = list(prep.transformers_[1][2])
        ohe = prep.named_transformers_["cat"]
        feat_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
        explainer = shap.TreeExplainer(rf)
        agg = {}
        for n, imp in zip(feat_names, rf.feature_importances_):
            o = _orig_of(n, num_cols, cat_cols)
            agg[o] = agg.get(o, 0.0) + float(imp)
        global_importance = dict(sorted(agg.items(), key=lambda kv: kv[1], reverse=True))
        return {
            "model": model, "prep": prep, "rf": rf,
            "num_cols": num_cols, "cat_cols": cat_cols,
            "feat_names": feat_names, "explainer": explainer,
            "threshold": threshold, "global_importance": global_importance,
        }
    except Exception:
        return None


def _risk_level(p):
    return "Low" if p < 0.30 else ("Medium" if p < 0.60 else "High")


def _recommendation(p):
    if p < 0.30:
        return "Low risk. Continue regular engagement check-ins."
    if p < 0.60:
        return ("Medium risk. Schedule a 1-on-1 to discuss career growth, "
                "workload, and satisfaction.")
    return ("High risk. Immediate retention conversation recommended. "
            "Review compensation, role fit, and work-life balance.")


def local_explain(payload, art):
    df = pd.DataFrame([payload])
    prob = float(art["model"].predict_proba(df)[0][1])
    pred = "Will Leave" if prob >= art["threshold"] else "Will Stay"
    risk = _risk_level(prob)
    rec = _recommendation(prob)

    X = art["prep"].transform(df)
    sv = art["explainer"].shap_values(X)
    if isinstance(sv, list):
        contrib = np.array(sv[1])[0]
    else:
        arr = np.asarray(sv)
        contrib = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    ev = art["explainer"].expected_value
    base = float(ev[1]) if np.ndim(ev) else float(ev)

    agg = {}
    for n, v in zip(art["feat_names"], contrib):
        o = _orig_of(n, art["num_cols"], art["cat_cols"])
        agg[o] = agg.get(o, 0.0) + float(v)

    items = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
    contributions = [{
        "feature": o, "label": LABELS.get(o, o), "value": round(v, 4),
        "input": payload.get(o), "direction": "naik" if v > 0 else "turun",
    } for o, v in items]

    if "local_predictions" not in st.session_state:
        st.session_state["local_predictions"] = []
    st.session_state["local_predictions"].insert(0, {
        "timestamp": datetime.utcnow().isoformat(),
        "probability": prob,
        "prediction": pred,
        "risk_level": risk,
    })

    return {
        "probability": round(prob, 4), "prediction": pred, "risk_level": risk,
        "recommendation": rec, "base_value": round(base, 4), "contributions": contributions,
    }


def local_feature_importance(art, top=12):
    items = list(art["global_importance"].items())[:top]
    return [{"feature": o, "label": LABELS.get(o, o), "importance": round(v, 4)} for o, v in items]

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentinel · HR Retention Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Clean Enterprise B2B Design System (Tailwind / Slate Inspired) ────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-main: #0b0f19;
    --card-bg: #131b2e;
    --card-border: #1e293b;
    --card-hover: #26334d;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    
    --brand: #0284c7;
    --brand-light: #38bdf8;
    
    --status-safe: #10b981;
    --status-safe-bg: rgba(16, 185, 129, 0.12);
    --status-warning: #f59e0b;
    --status-warning-bg: rgba(245, 158, 11, 0.12);
    --status-danger: #f43f5e;
    --status-danger-bg: rgba(244, 63, 94, 0.12);
}

/* FORCE FULL DARK THEME ON STREAMLIT ROOT & ALL VIEWPORTS */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .stApp, section.main, .main {
    background-color: #0b0f19 !important;
    color: #f8fafc !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Hide default menus but KEEP sidebar control button visible */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

header[data-testid="stHeader"] {
    background-color: transparent !important;
}

/* Ensure the sidebar reopen/collapse button is always visible & stylish */
[data-testid="stSidebarCollapsedControl"] {
    visibility: visible !important;
    display: flex !important;
    background-color: #131b2e !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
    color: #f8fafc !important;
    margin-left: 0.75rem !important;
    margin-top: 0.5rem !important;
    z-index: 999999 !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4) !important;
    cursor: pointer !important;
}
[data-testid="stSidebarCollapsedControl"]:hover {
    background-color: #1e293b !important;
    border-color: #38bdf8 !important;
}
[data-testid="stSidebarCollapsedControl"] svg {
    fill: #38bdf8 !important;
    stroke: #38bdf8 !important;
}
.block-container {
    padding: 1.5rem 2.5rem 3rem !important;
    max-width: 1360px;
    background-color: transparent !important;
}

/* Sidebar Full Dark Styling */
section[data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stSidebarNav"] {
    background-color: #0d1322 !important;
    border-right: 1px solid var(--card-border) !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div {
    color: #94a3b8;
}

/* Top Executive Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0e172a 0%, #0f2038 50%, #111c33 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 1.4rem 1.75rem;
    margin-bottom: 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.4);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #0284c7, #38bdf8, #10b981);
}
.hero-left {
    flex: 1;
}
.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #38bdf8;
    background: rgba(2, 132, 199, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 0.5rem;
}
.live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: #10b981;
    display: inline-block;
}
.hero-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #f8fafc !important;
    letter-spacing: -0.025em;
    margin: 0 0 0.35rem 0;
}
.hero-desc {
    font-size: 0.88rem;
    color: #94a3b8 !important;
    margin: 0;
    line-height: 1.5;
}
.hero-metrics {
    display: flex;
    gap: 0.75rem;
    align-items: center;
}
.hero-metric-item {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 0.65rem 0.95rem;
    min-width: 110px;
    text-align: right;
}
.m-label {
    display: block;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    color: #64748b;
    letter-spacing: 0.04em;
}
.m-val {
    display: block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.25rem;
    font-weight: 700;
    margin: 2px 0;
}
.m-sub {
    display: block;
    font-size: 0.7rem;
    color: #94a3b8;
}
.text-brand { color: #38bdf8; }
.text-accent { color: #818cf8; }
.text-emerald { color: #10b981; }

/* Preset Command Bar */
.preset-box {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
}
.preset-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.6rem;
}
.preset-title {
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #38bdf8;
    display: flex;
    align-items: center;
    gap: 6px;
}
.preset-summary-pill {
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 0.82rem;
    color: #cbd5e1;
    margin-top: 0.6rem;
    line-height: 1.5;
}

/* Cards & Containers */
.card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.card-header {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

/* Form Container Dark Override */
div[data-testid="stForm"] {
    background-color: #131b2e !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
}

/* All Inputs: Selectbox, NumberInput, Text, Sliders Dark Override */
div[data-baseweb="select"] > div {
    background-color: #0f172a !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
    color: #f8fafc !important;
}
div[data-baseweb="select"] * {
    color: #f8fafc !important;
}

div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background-color: #0f172a !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
}

input, [data-testid="stNumberInput"] input {
    background-color: #0f172a !important;
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
    caret-color: #38bdf8 !important;
    border: none !important;
}

/* Dropdown popovers / menus */
div[data-baseweb="popover"], div[data-baseweb="popover"] > div, 
ul[role="listbox"], li[role="option"], div[role="listbox"], div[data-baseweb="menu"] {
    background-color: #0d1322 !important;
    color: #cbd5e1 !important;
    border: 1px solid #1e293b !important;
}
li[role="option"]:hover, li[data-baseweb="menu-item"]:hover {
    background-color: #1e293b !important;
    color: #38bdf8 !important;
}

/* Form inputs & labels clean styling */
label, p, span, .stSelectbox label, .stSlider label, .stNumberInput label {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: #94a3b8 !important;
}

/* Tabs Styling */
div[data-testid="stTabs"] {
    background-color: transparent !important;
}
div[data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--card-border) !important;
    background-color: transparent !important;
}
div[data-baseweb="tab-list"] button[data-baseweb="tab"] {
    padding: 8px 16px;
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--text-secondary) !important;
    background-color: transparent !important;
    border-radius: 6px 6px 0 0;
    border: none !important;
}
div[data-baseweb="tab-list"] button[aria-selected="true"] {
    color: var(--brand-light) !important;
    border-bottom: 2px solid var(--brand-light) !important;
    background-color: transparent !important;
}

/* KPI Metric Cards */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.25rem;
}
.kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 1.1rem 1.25rem;
}
.kpi-title {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0.4rem 0 0.2rem;
    font-family: 'JetBrains Mono', monospace;
}
.kpi-desc {
    font-size: 0.78rem;
    color: var(--text-secondary);
}

/* Verdict Banner */
.verdict-box {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 1.25rem 1.5rem;
    border-radius: 10px;
    margin-bottom: 1.25rem;
    border: 1px solid transparent;
}
.verdict-box.safe {
    background: var(--status-safe-bg);
    border-color: rgba(16, 185, 129, 0.3);
}
.verdict-box.warning {
    background: var(--status-warning-bg);
    border-color: rgba(245, 158, 11, 0.3);
}
.verdict-box.danger {
    background: var(--status-danger-bg);
    border-color: rgba(244, 63, 94, 0.3);
}

.verdict-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
    color: var(--text-secondary);
}
.verdict-main {
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 0.2rem;
}
.verdict-pill {
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
}
.verdict-pill.safe { background: var(--status-safe); color: #022c22; }
.verdict-pill.warning { background: var(--status-warning); color: #451a03; }
.verdict-pill.danger { background: var(--status-danger); color: #fff; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background-color: var(--brand) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.65rem 1.5rem !important;
    font-size: 0.92rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: #0369a1 !important;
}

.recommendation-box {
    background: #0f172a;
    border-left: 3px solid var(--brand);
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.25rem;
    font-size: 0.9rem;
    color: #cbd5e1;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# ── Preset Profile Definitions (High Quality Demo Presets) ─────────────────────
PRESETS = {
    "Pilih Profil Preset...": None,
    "🚨 Kasus 1: Risiko Tinggi (Sales Executive, Overtime & Jarak Jauh)": {
        "Age": 31, "BusinessTravel": "Travel_Frequently", "DailyRate": 600,
        "Department": "Sales", "DistanceFromHome": 22, "Education": 3,
        "EducationField": "Marketing", "EnvironmentSatisfaction": 1,
        "Gender": "Male", "HourlyRate": 55, "JobInvolvement": 2,
        "JobLevel": 2, "JobRole": "Sales Executive", "JobSatisfaction": 1,
        "MaritalStatus": "Single", "MonthlyIncome": 3500, "MonthlyRate": 12000,
        "NumCompaniesWorked": 4, "OverTime": "Yes", "PercentSalaryHike": 12,
        "PerformanceRating": 3, "RelationshipSatisfaction": 2, "StockOptionLevel": 0,
        "TotalWorkingYears": 6, "TrainingTimesLastYear": 1, "WorkLifeBalance": 1,
        "YearsAtCompany": 2, "YearsInCurrentRole": 1, "YearsSinceLastPromotion": 1,
        "YearsWithCurrManager": 1
    },
    "🛡️ Kasus 2: Risiko Rendah (Senior R&D Director, Stabil & Opsi Saham)": {
        "Age": 42, "BusinessTravel": "Travel_Rarely", "DailyRate": 950,
        "Department": "Research & Development", "DistanceFromHome": 3, "Education": 4,
        "EducationField": "Life Sciences", "EnvironmentSatisfaction": 4,
        "Gender": "Female", "HourlyRate": 75, "JobInvolvement": 3,
        "JobLevel": 4, "JobRole": "Research Director", "JobSatisfaction": 4,
        "MaritalStatus": "Married", "MonthlyIncome": 13500, "MonthlyRate": 18000,
        "NumCompaniesWorked": 1, "OverTime": "No", "PercentSalaryHike": 17,
        "PerformanceRating": 3, "RelationshipSatisfaction": 4, "StockOptionLevel": 2,
        "TotalWorkingYears": 18, "TrainingTimesLastYear": 3, "WorkLifeBalance": 3,
        "YearsAtCompany": 12, "YearsInCurrentRole": 7, "YearsSinceLastPromotion": 2,
        "YearsWithCurrManager": 6
    },
    "⚖️ Kasus 3: Risiko Menengah (Lab Tech, Promosi Tertunda & Lembur)": {
        "Age": 29, "BusinessTravel": "Travel_Rarely", "DailyRate": 750,
        "Department": "Research & Development", "DistanceFromHome": 14, "Education": 2,
        "EducationField": "Technical Degree", "EnvironmentSatisfaction": 2,
        "Gender": "Male", "HourlyRate": 62, "JobInvolvement": 3,
        "JobLevel": 1, "JobRole": "Laboratory Technician", "JobSatisfaction": 2,
        "MaritalStatus": "Single", "MonthlyIncome": 4100, "MonthlyRate": 13500,
        "NumCompaniesWorked": 2, "OverTime": "Yes", "PercentSalaryHike": 13,
        "PerformanceRating": 3, "RelationshipSatisfaction": 3, "StockOptionLevel": 0,
        "TotalWorkingYears": 5, "TrainingTimesLastYear": 2, "WorkLifeBalance": 2,
        "YearsAtCompany": 4, "YearsInCurrentRole": 3, "YearsSinceLastPromotion": 3,
        "YearsWithCurrManager": 2
    }
}

PRESET_DESCRIPTIONS = {
    "🚨 Kasus 1: Risiko Tinggi (Sales Executive, Overtime & Jarak Jauh)": 
        "⚠️ <b>Profil Kasus 1:</b> Pria, 31 thn, Sales Executive. Sering lembur, dinas luar sering, jarak 22 km, kepuasan kerja rendah (1/4), gaji $3,500/bln. Diprediksi Flight Risk Tinggi.",
    "🛡️ Kasus 2: Risiko Rendah (Senior R&D Director, Stabil & Opsi Saham)": 
        "🛡️ <b>Profil Kasus 2:</b> Wanita, 42 thn, Research Director. Tidak lembur, jarak 3 km, masa kerja 12 thn, kepuasan maksimal (4/4), gaji $13,500/bln + opsi saham. Diprediksi Sangat Stabil.",
    "⚖️ Kasus 3: Risiko Menengah (Lab Tech, Promosi Tertunda & Lembur)": 
        "⚖️ <b>Profil Kasus 3:</b> Pria, 29 thn, Lab Technician. Lembur Yes, jarak 14 km, belum promosi 3 thn, gaji $4,100/bln. Kasus batas (borderline) mendekati threshold 0.28."
}


def load_preset(preset_key):
    if preset_key and PRESETS.get(preset_key):
        for k, v in PRESETS[preset_key].items():
            st.session_state[f"input_{k}"] = v


# ── Helper Visualization Functions (Clean Plotly Charts) ──────────────────────
def clean_plotly_theme(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter", "color": "#94a3b8", "size": 12},
        margin=dict(t=36, b=24, l=12, r=12),
        title_font={"family": "Inter", "size": 13, "color": "#f8fafc"},
        legend={"font": {"color": "#94a3b8"}},
    )
    fig.update_xaxes(gridcolor="#1e293b", zeroline=False)
    fig.update_yaxes(gridcolor="#1e293b", zeroline=False)
    return fig


def render_shap_waterfall(contribs):
    """Clean horizontal diverging bar chart representing SHAP local attributions."""
    c = contribs[::-1]
    labels = [x["label"] for x in c]
    vals = [x["value"] for x in c]
    inputs = [str(x["input"]) for x in c]
    bar_colors = ["#f43f5e" if v > 0 else "#10b981" for v in vals]

    fig = go.Figure(go.Bar(
        y=labels,
        x=vals,
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"Input: {inp}" for inp in inputs],
        textposition="outside",
        textfont=dict(color="#64748b", size=10),
        hovertemplate="<b>%{y}</b><br>Kontribusi SHAP: %{x:+.4f}<br>%{text}<extra></extra>",
        cliponaxis=False,
    ))
    fig.add_vline(x=0, line_color="#334155", line_width=1.5)
    fig.update_layout(
        xaxis_title="← Menahan Retensi (Negatif)  |  Mendorong Resign (Positif) →",
        xaxis=dict(title_font=dict(size=11, color="#64748b")),
    )
    return clean_plotly_theme(fig, height=360)


def render_risk_gauge(prob):
    """Clean bullet/gauge meter showing probability vs the 0.28 threshold."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"family": "JetBrains Mono", "size": 36, "color": "#f8fafc"}},
        title={"text": "Probabilitas Attrition", "font": {"family": "Inter", "size": 13, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#334155"},
            "bar": {"color": "#f43f5e" if prob >= 0.28 else "#10b981", "thickness": 0.28},
            "bgcolor": "#131b2e",
            "borderwidth": 1,
            "bordercolor": "#1e293b",
            "steps": [
                {"range": [0, 28], "color": "rgba(16, 185, 129, 0.15)"},
                {"range": [28, 60], "color": "rgba(245, 158, 11, 0.15)"},
                {"range": [60, 100], "color": "rgba(244, 63, 94, 0.15)"},
            ],
            "threshold": {
                "line": {"color": "#38bdf8", "width": 3},
                "thickness": 0.8,
                "value": 28,  # Calibrated operational threshold
            },
        },
    ))
    fig.update_layout(height=180, margin=dict(t=30, b=10, l=25, r=25), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def employee_summary(payload, res):
    """Ringkasan eksekutif profil karyawan & temuan SHAP."""
    gender_id = "Pria" if payload["Gender"] == "Male" else "Wanita"
    ot = "sering lembur (OverTime)" if payload["OverTime"] == "Yes" else "tidak bekerja lembur"
    travel_map = {
        "Non-Travel": "tidak bepergian dinas",
        "Travel_Rarely": "jarang dinas luar",
        "Travel_Frequently": "sering dinas luar kota",
    }
    travel = travel_map.get(payload["BusinessTravel"], "")
    
    profil = (
        f"{gender_id}, usia {payload['Age']} tahun ({payload['MaritalStatus']}), "
        f"bekerja sebagai <b>{payload['JobRole']}</b> pada Departemen <b>{payload['Department']}</b>. "
        f"Kompensasi bulanan <b>${payload['MonthlyIncome']:,}</b> dengan masa kerja <b>{payload['YearsAtCompany']} tahun</b> "
        f"(Level Jabatan {payload['JobLevel']}). Tercatat {ot} dan {travel}."
    )
    
    contribs = res.get("contributions", [])
    drivers = [c for c in contribs if c["direction"] == "naik"][:3]
    anchors = [c for c in contribs if c["direction"] == "turun"][:3]
    
    driver_text = ", ".join([f"<b>{c['label']}</b>" for c in drivers]) if drivers else "tidak ada faktor risiko dominan"
    anchor_text = ", ".join([f"<b>{c['label']}</b>" for c in anchors]) if anchors else "tidak ada faktor penahan dominan"
    
    risk_id = {"Low": "Rendah", "Medium": "Sedang", "High": "Tinggi"}[res["risk_level"]]
    prob_pct = res["probability"] * 100
    
    analisis = (
        f"Sistem mengklasifikasikan karyawan ini dalam kategori <b>Risiko {risk_id}</b> ({prob_pct:.1f}%). "
        f"Pendorong utama risiko keluar adalah {driver_text}. "
        f"Sementara penahan retensi yang paling kuat adalah {anchor_text}."
    )
    return profil, analisis


# ── Sidebar Navigation & System Monitor ───────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:1.5rem;padding-bottom:1rem;border-bottom:1px solid #1e293b">
      <div style="background:#0284c7;color:#fff;font-weight:700;padding:7px 11px;border-radius:8px;font-size:15px;box-shadow:0 2px 8px rgba(2,132,199,0.3)">ST</div>
      <div>
        <div style="font-weight:700;font-size:16px;color:#f8fafc;letter-spacing:-0.01em">SENTINEL</div>
        <div style="font-size:10.5px;color:#64748b;letter-spacing:0.06em;font-weight:600">RETENTION ANALYTICS v3.2</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("Menu Navigasi", ["Prediksi Risiko", "Analitik Global", "Tentang & Metodologi"], label_visibility="collapsed")

    # API Status Check with Embedded Standalone Fallback
    api_online, model_loaded = False, False
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2).json()
        api_online = True
        model_loaded = bool(resp.get("model_loaded"))
    except Exception:
        pass

    standalone_art = None if (api_online and model_loaded) else load_standalone_artifacts()
    if api_online and model_loaded:
        status_color = "#10b981"
        status_text = "Operational (API)"
    elif standalone_art is not None:
        status_color = "#10b981"
        status_text = "Operational (Embedded)"
    else:
        status_color = "#f43f5e"
        status_text = "Offline" if not api_online else "Model Unloaded"

    st.markdown(f"""
    <div class="card" style="margin-top:1.5rem;padding:1.1rem">
      <div class="card-header">System Health & Spec</div>
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;margin-bottom:9px">
        <span style="color:#94a3b8">Inference API</span>
        <span style="color:{status_color};font-weight:600">● {status_text}</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;margin-bottom:9px">
        <span style="color:#94a3b8">Active Model</span>
        <span style="font-family:'JetBrains Mono';color:#f8fafc">Random Forest</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;margin-bottom:9px">
        <span style="color:#94a3b8">Decision Threshold</span>
        <span style="font-family:'JetBrains Mono';color:#38bdf8">0.28 (Calibrated)</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px">
        <span style="color:#94a3b8">Explainability</span>
        <span style="font-family:'JetBrains Mono';color:#10b981">SHAP Trees</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: PREDIKSI RISIKO INDIVIDU
# ══════════════════════════════════════════════════════════════════════════════
if page == "Prediksi Risiko":
    # Executive Top Hero Banner
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-left">
        <div class="hero-tag">
          <span class="live-dot"></span> PROACTIVE TALENT RISK PLATFORM · ENTERPRISE DS
        </div>
        <h1 class="hero-title">Sentinel · HR Attrition & Retention Intelligence</h1>
        <p class="hero-desc">
          Sistem inferensi real-time berbasis <b>Random Forest & SMOTE</b> dengan penjelasan <b>SHAP TreeExplainer</b>, 
          dikalibrasi pada threshold <b>0.28</b> untuk memaksimalkan deteksi dini retensi talent (Recall 70.2%).
        </p>
      </div>
      <div class="hero-metrics">
        <div class="hero-metric-item">
          <span class="m-label">TEST ROC-AUC</span>
          <span class="m-val text-brand">0.782</span>
          <span class="m-sub">Holdout Set</span>
        </div>
        <div class="hero-metric-item">
          <span class="m-label">5-FOLD CV AUC</span>
          <span class="m-val text-accent">0.822</span>
          <span class="m-sub">± 0.030 Std</span>
        </div>
        <div class="hero-metric-item">
          <span class="m-label">TUNED RECALL</span>
          <span class="m-val text-emerald">70.2%</span>
          <span class="m-sub">Threshold 0.28</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Interactive Scenario Preset Bar
    st.markdown("""
    <div class="preset-box">
      <div class="preset-header">
        <div class="preset-title">⚡ Interactive Scenario Simulator (Pilih profil simulasi untuk demo instan)</div>
      </div>
    """, unsafe_allow_html=True)

    selected_preset = st.selectbox(
        "Pilih skenario karyawan siap uji:",
        list(PRESETS.keys()),
        index=0,
        label_visibility="collapsed",
        help="Pilih contoh profil siap pakai agar tidak perlu mengisi form secara manual saat interview/demonstrasi."
    )
    if selected_preset != "Pilih Profil Preset...":
        load_preset(selected_preset)
        desc_html = PRESET_DESCRIPTIONS.get(selected_preset, "")
        if desc_html:
            st.markdown(f"<div class='preset-summary-pill'>{desc_html}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Form with 4 Organized Tabs
    with st.form("prediction_form"):
        tab1, tab2, tab3, tab4 = st.tabs([
            "📋 1. Profil & Demografi",
            "💼 2. Posisi & Departemen",
            "💳 3. Kompensasi & Masa Kerja",
            "🌟 4. Kepuasan & Work-Life"
        ])

        with tab1:
            col1, col2, col3 = st.columns(3)
            with col1:
                Age = st.slider("Usia (Tahun)", 18, 65, st.session_state.get("input_Age", 32))
                Gender = st.selectbox("Jenis Kelamin", ["Male", "Female"],
                                      index=0 if st.session_state.get("input_Gender", "Male") == "Male" else 1)
            with col2:
                MaritalStatus = st.selectbox("Status Pernikahan", ["Single", "Married", "Divorced"],
                                             index=["Single", "Married", "Divorced"].index(st.session_state.get("input_MaritalStatus", "Single")))
                DistanceFromHome = st.slider("Jarak Rumah ke Kantor (km)", 1, 30, st.session_state.get("input_DistanceFromHome", 8))
            with col3:
                Education = st.selectbox("Tingkat Pendidikan", [1, 2, 3, 4, 5],
                                         index=st.session_state.get("input_Education", 3) - 1,
                                         format_func=lambda x: {1: "Di bawah Diploma", 2: "Diploma (D3)", 3: "Sarjana (S1)", 4: "Magister (S2)", 5: "Doktor (S3)"}[x])
                EducationField = st.selectbox("Latar Belakang Studi",
                                              ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"],
                                              index=["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"].index(st.session_state.get("input_EducationField", "Life Sciences")))

        with tab2:
            col1, col2, col3 = st.columns(3)
            with col1:
                Department = st.selectbox("Departemen", ["Sales", "Research & Development", "Human Resources"],
                                          index=["Sales", "Research & Development", "Human Resources"].index(st.session_state.get("input_Department", "Sales")))
                JobRole = st.selectbox("Peran / Posisi",
                                       ["Sales Executive", "Research Scientist", "Laboratory Technician",
                                        "Manufacturing Director", "Healthcare Representative", "Manager",
                                        "Sales Representative", "Research Director", "Human Resources"],
                                       index=["Sales Executive", "Research Scientist", "Laboratory Technician",
                                              "Manufacturing Director", "Healthcare Representative", "Manager",
                                              "Sales Representative", "Research Director", "Human Resources"].index(st.session_state.get("input_JobRole", "Sales Executive")))
            with col2:
                JobLevel = st.selectbox("Level Jabatan", [1, 2, 3, 4, 5], index=st.session_state.get("input_JobLevel", 2) - 1)
                BusinessTravel = st.selectbox("Frekuensi Dinas Luar", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
                                              index=["Non-Travel", "Travel_Rarely", "Travel_Frequently"].index(st.session_state.get("input_BusinessTravel", "Travel_Rarely")))
            with col3:
                OverTime = st.selectbox("Bekerja Lembur (OverTime)?", ["No", "Yes"],
                                        index=1 if st.session_state.get("input_OverTime", "No") == "Yes" else 0)
                NumCompaniesWorked = st.slider("Jumlah Perusahaan Sebelumnya", 0, 10, st.session_state.get("input_NumCompaniesWorked", 2))
                TotalWorkingYears = st.slider("Total Pengalaman Kerja (Tahun)", 0, 40, st.session_state.get("input_TotalWorkingYears", 8))

        with tab3:
            col1, col2, col3 = st.columns(3)
            with col1:
                MonthlyIncome = st.number_input("Gaji Bulanan ($ / Month)", 1000, 25000, st.session_state.get("input_MonthlyIncome", 4500), step=250)
                StockOptionLevel = st.selectbox("Kepemilikan Opsi Saham (Level)", [0, 1, 2, 3],
                                                index=st.session_state.get("input_StockOptionLevel", 0))
                PercentSalaryHike = st.slider("Persentase Kenaikan Gaji Terakhir (%)", 10, 25, st.session_state.get("input_PercentSalaryHike", 14))
            with col2:
                DailyRate = st.number_input("Daily Rate", 100, 2000, st.session_state.get("input_DailyRate", 800), step=50)
                HourlyRate = st.number_input("Hourly Rate", 30, 100, st.session_state.get("input_HourlyRate", 65), step=5)
                MonthlyRate = st.number_input("Monthly Rate", 2000, 27000, st.session_state.get("input_MonthlyRate", 14000), step=500)
            with col3:
                YearsAtCompany = st.slider("Masa Kerja di Perusahaan (Tahun)", 0, 40, st.session_state.get("input_YearsAtCompany", 4))
                YearsInCurrentRole = st.slider("Masa Kerja pada Posisi Ini (Tahun)", 0, 20, st.session_state.get("input_YearsInCurrentRole", 2))
                YearsSinceLastPromotion = st.slider("Tahun Sejak Promosi Terakhir", 0, 15, st.session_state.get("input_YearsSinceLastPromotion", 1))
                YearsWithCurrManager = st.slider("Lama Bekerja dengan Manajer Ini (Tahun)", 0, 20, st.session_state.get("input_YearsWithCurrManager", 2))

        with tab4:
            st.caption("Skala Penilaian Kuesioner: 1 (Sangat Rendah) hingga 4 (Sangat Tinggi)")
            s1, s2, s3 = st.columns(3)
            with s1:
                JobSatisfaction = st.selectbox("Kepuasan Kerja (Job Satisfaction)", [1, 2, 3, 4], index=st.session_state.get("input_JobSatisfaction", 3) - 1)
                EnvironmentSatisfaction = st.selectbox("Kepuasan Lingkungan Kerja", [1, 2, 3, 4], index=st.session_state.get("input_EnvironmentSatisfaction", 3) - 1)
            with s2:
                WorkLifeBalance = st.selectbox("Work-Life Balance", [1, 2, 3, 4], index=st.session_state.get("input_WorkLifeBalance", 3) - 1)
                RelationshipSatisfaction = st.selectbox("Kepuasan Hubungan Rekan Kerja", [1, 2, 3, 4], index=st.session_state.get("input_RelationshipSatisfaction", 3) - 1)
            with s3:
                JobInvolvement = st.selectbox("Keterlibatan Kerja (Involvement)", [1, 2, 3, 4], index=st.session_state.get("input_JobInvolvement", 3) - 1)
                PerformanceRating = st.selectbox("Rating Kinerja Terakhir", [3, 4], index=0 if st.session_state.get("input_PerformanceRating", 3) == 3 else 1)
            TrainingTimesLastYear = st.slider("Frekuensi Pelatihan Tahun Lalu", 0, 6, st.session_state.get("input_TrainingTimesLastYear", 2))

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("⚡ Jalankan Analisis Risiko Retensi →", use_container_width=True)

    if submitted:
        payload = {
            "Age": Age, "BusinessTravel": BusinessTravel, "DailyRate": DailyRate,
            "Department": Department, "DistanceFromHome": DistanceFromHome, "Education": Education,
            "EducationField": EducationField, "EnvironmentSatisfaction": EnvironmentSatisfaction,
            "Gender": Gender, "HourlyRate": HourlyRate, "JobInvolvement": JobInvolvement,
            "JobLevel": JobLevel, "JobRole": JobRole, "JobSatisfaction": JobSatisfaction,
            "MaritalStatus": MaritalStatus, "MonthlyIncome": MonthlyIncome, "MonthlyRate": MonthlyRate,
            "NumCompaniesWorked": NumCompaniesWorked, "OverTime": OverTime,
            "PercentSalaryHike": PercentSalaryHike, "PerformanceRating": PerformanceRating,
            "RelationshipSatisfaction": RelationshipSatisfaction, "StockOptionLevel": StockOptionLevel,
            "TotalWorkingYears": TotalWorkingYears, "TrainingTimesLastYear": TrainingTimesLastYear,
            "WorkLifeBalance": WorkLifeBalance, "YearsAtCompany": YearsAtCompany,
            "YearsInCurrentRole": YearsInCurrentRole, "YearsSinceLastPromotion": YearsSinceLastPromotion,
            "YearsWithCurrManager": YearsWithCurrManager,
        }

        try:
            with st.spinner("Menghitung skor risiko & atribusi SHAP..."):
                if api_online and model_loaded:
                    resp = requests.post(f"{API_URL}/explain", json=payload, timeout=20)
                    resp.raise_for_status()
                    res = resp.json()
                elif standalone_art is not None:
                    res = local_explain(payload, standalone_art)
                else:
                    raise RuntimeError("Model belum tersedia dan Inference API sedang offline.")

            prob = res["probability"]
            risk = res["risk_level"]
            pred = "Berisiko Keluar (Flight Risk)" if res["prediction"] == "Will Leave" else "Diprediksi Bertahan (Stable)"

            cls_map = {"Low": "safe", "Medium": "warning", "High": "danger"}
            badge_map = {"Low": "● Risiko Rendah", "Medium": "● Risiko Sedang", "High": "● Risiko Tinggi"}

            st.markdown(f"""
            <div class="verdict-box {cls_map[risk]}">
              <div>
                <div class="verdict-label">Hasil Klasifikasi Retensi</div>
                <div class="verdict-main">{pred}</div>
              </div>
              <div class="verdict-pill {cls_map[risk]}">{badge_map[risk]}</div>
            </div>
            """, unsafe_allow_html=True)

            col_left, col_right = st.columns([1, 1.4], gap="large")
            with col_left:
                st.plotly_chart(render_risk_gauge(prob), use_container_width=True)
                st.caption("ℹ️ **Ambang Batas Operasional (0.28):** Dituning secara spesifik untuk memprioritaskan deteksi dini (Recall 70.2%) terhadap potensi karyawan resign.")

                st.markdown("<div class='card-header' style='margin-top:1.25rem'>Rekomendasi Tindakan HR</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='recommendation-box'>{res['recommendation']}</div>", unsafe_allow_html=True)

            with col_right:
                st.markdown("<div class='card-header'>Faktor Utama Pendorong Prediksi (SHAP Analysis)</div>", unsafe_allow_html=True)
                st.plotly_chart(render_shap_waterfall(res["contributions"]), use_container_width=True)
                st.caption("Bar merah = mendorong risiko resign. Bar hijau = menahan karyawan bertahan.")

            # Summary Profile
            profil_txt, analisis_txt = employee_summary(payload, res)
            st.markdown(f"""
            <div class="card" style="margin-top:1rem">
              <div class="card-header">Ringkasan Profil & Narasi Analisis</div>
              <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.6;margin-bottom:0.75rem">{profil_txt}</p>
              <p style="font-size:0.88rem;color:#94a3b8;line-height:1.6;margin:0">{analisis_txt}</p>
            </div>
            """, unsafe_allow_html=True)

            # PDF Generation
            buffer = io.BytesIO()
            p = canvas.Canvas(buffer, pagesize=letter)
            width, height = letter

            p.setFillColorRGB(0.05, 0.08, 0.14)
            p.rect(0, height - 90, width, 90, stroke=0, fill=1)

            p.setFillColorRGB(1, 1, 1)
            p.setFont("Helvetica-Bold", 20)
            p.drawString(50, height - 48, "SENTINEL · HR RETENTION AUDIT REPORT")
            p.setFont("Helvetica", 10)
            p.setFillColorRGB(0.6, 0.7, 0.8)
            p.drawString(50, height - 68, "Confidential Employee Flight-Risk Assessment")

            # Prediction Summary
            p.setFillColorRGB(0.1, 0.1, 0.1)
            p.setFont("Helvetica-Bold", 13)
            p.drawString(50, height - 130, "1. Executive Summary")

            p.setFont("Helvetica", 11)
            p.drawString(50, height - 152, f"Status Prediksi: {pred}")
            p.drawString(50, height - 170, f"Skor Probabilitas: {prob * 100:.1f}% | Kategori: Risiko {risk}")

            # Profile Details
            p.setFont("Helvetica-Bold", 13)
            p.drawString(50, height - 210, "2. Profil Karyawan")
            p.setFont("Helvetica", 10)
            lines = tw_pdf.wrap(profil_txt.replace("<b>", "").replace("</b>", ""), width=90)
            curr_y = height - 230
            for l in lines:
                p.drawString(50, curr_y, l)
                curr_y -= 14

            # SHAP Top Drivers
            curr_y -= 15
            p.setFont("Helvetica-Bold", 13)
            p.drawString(50, curr_y, "3. Faktor Pendorong Utama (SHAP Local Drivers)")
            curr_y -= 20
            p.setFont("Helvetica-Bold", 9)
            p.drawString(50, curr_y, "Arah Dampak")
            p.drawString(180, curr_y, "Fitur Pengaruh")
            p.drawString(400, curr_y, "Nilai Input")
            curr_y -= 8
            p.setStrokeColorRGB(0.7, 0.7, 0.7)
            p.line(50, curr_y, width - 50, curr_y)
            curr_y -= 14

            p.setFont("Helvetica", 9)
            for d in res["contributions"][:6]:
                impact_label = "[+] Mendorong Keluar" if d["direction"] == "naik" else "[-] Menahan Bertahan"
                p.drawString(50, curr_y, impact_label)
                p.drawString(180, curr_y, str(d["label"])[:35])
                p.drawString(400, curr_y, str(d["input"]))
                curr_y -= 15

            # Recommendations
            curr_y -= 15
            p.setFont("Helvetica-Bold", 13)
            p.drawString(50, curr_y, "4. Rekomendasi Tindakan Retensi")
            curr_y -= 20
            p.setFont("Helvetica", 10)
            rec_lines = tw_pdf.wrap(res["recommendation"], width=90)
            for rl in rec_lines:
                p.drawString(50, curr_y, rl)
                curr_y -= 14

            p.showPage()
            p.save()

            st.download_button(
                label="📄 Unduh Laporan Audit PDF",
                data=buffer.getvalue(),
                file_name="sentinel_retention_report.pdf",
                mime="application/pdf",
            )

        except requests.exceptions.ConnectionError:
            st.error(f"Gagal menghubungi Inference API di {API_URL}. Pastikan backend sudah aktif: `uvicorn api.main:app --port 8000`")
        except Exception as e:
            st.error(f"Terjadi kesalahan pemrosesan: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: ANALITIK GLOBAL & MONITORING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Analitik Global":
    # Analytics Hero Banner
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-left">
        <div class="hero-tag">
          <span class="live-dot"></span> OPERATIONAL MONITORING & GLOBAL METRICS
        </div>
        <h1 class="hero-title">Dashboard Analitik & Monitoring Model</h1>
        <p class="hero-desc">
          Pemantauan distribusi risiko karyawan secara korporat, faktor global model, dan audit trail riwayat keputusan.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Fetch Global Feature Importance
    fi = []
    if api_online and model_loaded:
        try:
            fi = requests.get(f"{API_URL}/feature-importance?top=12", timeout=5).json()
        except Exception:
            fi = []
    elif standalone_art is not None:
        fi = local_feature_importance(standalone_art, top=12)

    # Fetch Past Predictions
    rows = []
    if api_online and model_loaded:
        try:
            resp = requests.get(f"{API_URL}/predictions?limit=100", timeout=5)
            rows = resp.json() if resp.status_code == 200 else []
        except Exception:
            rows = []
    else:
        rows = st.session_state.get("local_predictions", [])

    if not rows:
        st.info("Belum ada sesi prediksi yang tercatat di database lokal. Jalankan analisis di menu **Prediksi Risiko** untuk melihat metrik agregat.")
        if fi:
            st.markdown("<div class='card-header'>Faktor Attrition Paling Berpengaruh (Global Feature Importance)</div>", unsafe_allow_html=True)
            dfi = pd.DataFrame(fi).sort_values("importance")
            figi = go.Figure(go.Bar(
                x=dfi["importance"], y=dfi["label"], orientation="h",
                marker=dict(color="#0284c7")
            ))
            figi.update_layout(xaxis_title="Importance Score (Random Forest Gini)")
            st.plotly_chart(clean_plotly_theme(figi, height=380), use_container_width=True)
    else:
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        total_sessions = len(df)
        high_risk_count = int((df["risk_level"] == "High").sum())
        med_risk_count = int((df["risk_level"] == "Medium").sum())
        avg_prob = df["probability"].mean() * 100

        # KPI Metrics Grid
        st.markdown(f"""
        <div class="kpi-row">
          <div class="kpi-card">
            <div class="kpi-title">Total Evaluasi</div>
            <div class="kpi-value">{total_sessions}</div>
            <div class="kpi-desc">Sesi karyawan tercatat</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Risiko Tinggi (Intervensi)</div>
            <div class="kpi-value" style="color:#f43f5e">{high_risk_count}</div>
            <div class="kpi-desc">Prioritas tindakan retensi</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Risiko Sedang (Waspada)</div>
            <div class="kpi-value" style="color:#f59e0b">{med_risk_count}</div>
            <div class="kpi-desc">Pantau perkembangan berkala</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Rata-rata Flight Risk</div>
            <div class="kpi-value" style="color:#38bdf8">{avg_prob:.1f}%</div>
            <div class="kpi-desc">Probabilitas agregat</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b = st.columns([1.3, 1], gap="large")
        with col_a:
            st.markdown("<div class='card-header'>Faktor Attrition Paling Berpengaruh (Global Feature Importance)</div>", unsafe_allow_html=True)
            if fi:
                dfi = pd.DataFrame(fi).sort_values("importance")
                figi = go.Figure(go.Bar(
                    x=dfi["importance"], y=dfi["label"], orientation="h",
                    marker=dict(color="#0284c7")
                ))
                figi.update_layout(xaxis_title="Importance Score (Random Forest)")
                st.plotly_chart(clean_plotly_theme(figi, height=340), use_container_width=True)
        with col_b:
            st.markdown("<div class='card-header'>Distribusi Tingkat Risiko</div>", unsafe_allow_html=True)
            fig_pie = px.pie(
                df, names="risk_level", hole=0.6,
                color="risk_level",
                color_discrete_map={"Low": "#10b981", "Medium": "#f59e0b", "High": "#f43f5e"}
            )
            fig_pie.update_traces(textinfo="percent", textfont_color="#ffffff")
            st.plotly_chart(clean_plotly_theme(fig_pie, height=340), use_container_width=True)

        # Watchlist Table
        st.markdown("<div class='card-header' style='margin-top:1rem'>Watchlist Karyawan Prioritas Retensi (Risiko Tinggi)</div>", unsafe_allow_html=True)
        high_risk_df = df[df["risk_level"] == "High"].sort_values("probability", ascending=False)
        if not high_risk_df.empty:
            table_display = high_risk_df[["timestamp", "probability", "prediction"]].copy()
            table_display.columns = ["Waktu Prediksi", "Probabilitas Keluar", "Status"]
            table_display["Probabilitas Keluar"] = table_display["Probabilitas Keluar"].apply(lambda p: f"{p * 100:.1f}%")
            st.dataframe(table_display, use_container_width=True, hide_index=True)
        else:
            st.caption("Belum ada karyawan dengan kategori risiko tinggi yang tercatat.")

        if st.button("Hapus Riwayat Sesi"):
            try:
                if api_online and model_loaded:
                    requests.delete(f"{API_URL}/predictions")
                st.session_state["local_predictions"] = []
                st.success("Riwayat berhasil dibersihkan.")
                st.rerun()
            except Exception as e:
                st.error(f"Gagal menghapus riwayat: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: TENTANG & METODOLOGI MODEL
# ══════════════════════════════════════════════════════════════════════════════
else:
    # About Hero Banner
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-left">
        <div class="hero-tag">
          <span class="live-dot"></span> ARCHITECTURE & VERIFIED BENCHMARKS
        </div>
        <h1 class="hero-title">Tentang Sentinel & Integritas Metodologi</h1>
        <p class="hero-desc">
          Dokumentasi teknis menyeluruh: analisis trade-off bisnis, arsitektur microservice, dan hasil verifikasi evaluasi ML.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("""
        <div class="card">
          <div class="card-header">Latar Belakang Masalah Bisnis</div>
          <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.6">
            Turnover karyawan menimbulkan biaya signifikan bagi korporasi—berkisar antara <b>50% hingga 200% dari gaji tahunan karyawan</b> 
            untuk rekrutmen pengganti, onboarding, dan kehilangan produktivitas. Tim HR umumnya bertindak secara reaktif setelah surat resign masuk.
          </p>
          <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.6">
            <b>Sentinel</b> mentransformasi pendekatan tersebut menjadi proaktif dengan memprediksi potensi *flight risk* lebih awal, 
            disertai faktor penjelasan pendorong (*explainability*) agar intervensi manajemen tepat sasaran.
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
          <div class="card-header">Arsitektur & Tech Stack</div>
          <p style="font-size:0.88rem;color:#94a3b8;line-height:1.6">
            • <b>Machine Learning:</b> Scikit-Learn Random Forest Classifier + Imbalanced-Learn (SMOTE Pipeline)<br>
            • <b>Explainability:</b> SHAP TreeExplainer untuk atribusi lokal dan global<br>
            • <b>Backend Service:</b> FastAPI + SQLAlchemy (Database Logging) + Pydantic V2<br>
            • <b>User Interface:</b> Streamlit + Plotly Data Visualization<br>
            • <b>DevOps & CI/CD:</b> Docker Containerization + GitHub Actions Automated Testing
          </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
          <div class="card-header">Metrik Evaluasi Model (Verified)</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:1rem">
            <div style="background:#0f172a;padding:12px;border-radius:8px;border:1px solid #1e293b">
              <div style="font-size:11px;color:#64748b;font-weight:600">TEST ROC-AUC</div>
              <div style="font-size:22px;font-weight:700;color:#f8fafc;font-family:'JetBrains Mono'">0.782</div>
              <div style="font-size:11px;color:#94a3b8">Holdout test set (294 sampel)</div>
            </div>
            <div style="background:#0f172a;padding:12px;border-radius:8px;border:1px solid #1e293b">
              <div style="font-size:11px;color:#64748b;font-weight:600">5-FOLD CV AUC</div>
              <div style="font-size:22px;font-weight:700;color:#38bdf8;font-family:'JetBrains Mono'">0.822 ± 0.030</div>
              <div style="font-size:11px;color:#94a3b8">Stratified K-Fold (Training)</div>
            </div>
            <div style="background:#0f172a;padding:12px;border-radius:8px;border:1px solid #1e293b">
              <div style="font-size:11px;color:#64748b;font-weight:600">RECALL (TUNED)</div>
              <div style="font-size:22px;font-weight:700;color:#10b981;font-family:'JetBrains Mono'">70.2%</div>
              <div style="font-size:11px;color:#94a3b8">Threshold operasional 0.28</div>
            </div>
            <div style="background:#0f172a;padding:12px;border-radius:8px;border:1px solid #1e293b">
              <div style="font-size:11px;color:#64748b;font-weight:600">TEST F1-SCORE</div>
              <div style="font-size:22px;font-weight:700;color:#f8fafc;font-family:'JetBrains Mono'">0.49</div>
              <div style="font-size:11px;color:#94a3b8">Trade-off presisi vs recall</div>
            </div>
          </div>
          <p style="font-size:0.85rem;color:#94a3b8;line-height:1.5;margin:0">
            <b>Catatan Kalibrasi Threshold:</b> Threshold model disesuaikan ke <b>0.28</b> untuk memprioritaskan sensitivitas deteksi dini (Recall 70.2%). Dalam konteks retensi karyawan, biaya kegagalan mendeteksi karyawan yang akan resign jauh lebih tinggi dibanding biaya pemeriksaan preventif.
          </p>
        </div>
        """, unsafe_allow_html=True)
