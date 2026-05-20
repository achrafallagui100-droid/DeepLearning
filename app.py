# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  TunisChomPredict · app.py                                                 ║
# ║  Graduate Unemployment Risk Dashboard — Tunisia                             ║
# ║  Student: Achref Allegui | GR5 DS                                          ║
# ║  Run: streamlit run app.py                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Fix DeepFace LocallyConnected2D error

# ── Ensure all relative paths resolve from the script's own directory ──────────
# This fixes "file not found" errors when running from a different working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG — must be FIRST Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TunisChomPredict",
    page_icon="🇹🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
  --bg:        #06080d;
  --surface:   rgba(20, 24, 34, 0.6);
  --surface2:  rgba(30, 36, 50, 0.7);
  --border:    rgba(62, 207, 142, 0.15);
  --border-light: rgba(255, 255, 255, 0.08);
  --accent:    #3ecf8e;
  --accent-glow: rgba(62, 207, 142, 0.4);
  --accent2:   #6366f1;
  --accent2-glow: rgba(99, 102, 241, 0.4);
  --warn:      #fbbf24;
  --warn-glow: rgba(251, 191, 36, 0.4);
  --danger:    #f87171;
  --danger-glow: rgba(248, 113, 113, 0.4);
  --text:      #f8fafc;
  --text-dim:  #94a3b8;
  --text-muted:#475569;
}

*, html, body { box-sizing: border-box; }
html, body, [class*="css"] {
  font-family: 'Inter', system-ui, sans-serif !important;
  background-color: var(--bg) !important;
  color: var(--text) !important;
}

/* ── Glowing Background Blobs ── */
body::before {
  content: "";
  position: fixed;
  top: -150px; left: -150px;
  width: 500px; height: 500px;
  background: radial-gradient(circle, var(--accent2-glow) 0%, transparent 60%);
  filter: blur(100px);
  z-index: -1;
  opacity: 0.4;
  pointer-events: none;
}
body::after {
  content: "";
  position: fixed;
  bottom: -200px; right: -100px;
  width: 600px; height: 600px;
  background: radial-gradient(circle, var(--accent-glow) 0%, transparent 60%);
  filter: blur(120px);
  z-index: -1;
  opacity: 0.3;
  pointer-events: none;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
  background: rgba(10, 14, 23, 0.65) !important;
  backdrop-filter: blur(20px) !important;
  -webkit-backdrop-filter: blur(20px) !important;
  border-right: 1px solid var(--border-light) !important;
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Streamlit header ── */
[data-testid="stHeader"] {
  background: rgba(6, 8, 13, 0.7) !important;
  backdrop-filter: blur(12px) !important;
  -webkit-backdrop-filter: blur(12px) !important;
  border-bottom: 1px solid var(--border-light) !important;
}
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden !important; }
.block-container { padding-top: 2rem !important; }

/* ── Inputs: Selectbox & Slider ── */
[data-testid="stSelectbox"] > div > div {
  background: rgba(255, 255, 255, 0.03) !important;
  backdrop-filter: blur(10px) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 10px !important;
  transition: all 0.3s ease;
}
[data-testid="stSelectbox"] > div > div:hover {
  border-color: rgba(255, 255, 255, 0.2) !important;
  box-shadow: 0 0 10px rgba(255,255,255,0.05);
}
[data-testid="stSlider"] > div > div > div { background: var(--border-light) !important; }
[data-testid="stSlider"] [role="slider"] {
  background: var(--accent) !important;
  box-shadow: 0 0 12px var(--accent-glow) !important;
  border: 2px solid #fff !important;
}

/* ── Tooltips / Badges ── */
.badge-low  { background:rgba(74,222,128,0.15); color:#4ade80; border:1px solid rgba(74,222,128,0.3); padding:4px 14px; border-radius:999px; font-size:.82rem; font-weight:600; text-shadow: 0 0 8px rgba(74,222,128,0.4); }
.badge-mod  { background:rgba(251,191,36,0.15); color:#fbbf24; border:1px solid rgba(251,191,36,0.3); padding:4px 14px; border-radius:999px; font-size:.82rem; font-weight:600; text-shadow: 0 0 8px rgba(251,191,36,0.4); }
.badge-crit { background:rgba(248,113,113,0.15); color:#f87171; border:1px solid rgba(248,113,113,0.3); padding:4px 14px; border-radius:999px; font-size:.82rem; font-weight:600; text-shadow: 0 0 8px rgba(248,113,113,0.4); }

/* ── Metric cards & Standard cards ── */
[data-testid="stMetric"], .card {
  background: var(--surface);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid var(--border-light);
  border-radius: 16px;
  padding: 1.4rem 1.6rem;
  margin: 0.6rem 0;
  transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
  box-shadow: 0 4px 20px rgba(0,0,0,0.2);
}
[data-testid="stMetric"]:hover, .card:hover {
  transform: translateY(-3px);
  border-color: rgba(255,255,255,0.15);
  box-shadow: 0 8px 30px rgba(0,0,0,0.3);
}

.card-low   { border-left: 4px solid var(--accent);  background: linear-gradient(135deg, rgba(62,207,142,.08), var(--surface)); }
.card-mod   { border-left: 4px solid var(--warn);    background: linear-gradient(135deg, rgba(251,191,36,.08), var(--surface)); }
.card-crit  { border-left: 4px solid var(--danger);  background: linear-gradient(135deg, rgba(248,113,113,.08), var(--surface)); }

[data-testid="stMetricLabel"] {
  font-size: 0.68rem !important;
  letter-spacing: 0.18em !important;
  text-transform: uppercase !important;
  color: var(--text-dim) !important;
  font-weight: 600 !important;
}
[data-testid="stMetricValue"] {
  font-size: 2.2rem !important;
  font-weight: 800 !important;
  color: var(--text) !important;
  text-shadow: 0 2px 10px rgba(255,255,255,0.1) !important;
}

/* ── Typography ── */
.val-display {
  font-family: 'JetBrains Mono', monospace;
  font-size: 3.4rem;
  font-weight: 800;
  line-height: 1;
  letter-spacing: -0.02em;
  text-shadow: 0 0 20px rgba(255,255,255,0.15);
}
.label-sm {
  font-size: 0.65rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--text-dim);
  font-weight: 600;
  margin: 1.4rem 0 0.5rem;
  display: block;
}
.hero-title {
  font-size: 2.6rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.15;
  background: linear-gradient(90deg, #fff, #94a3b8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-title .hl { 
  background: linear-gradient(90deg, var(--accent), #2dd4bf);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  filter: drop-shadow(0 0 8px var(--accent-glow));
}
.hero-sub { font-size: 0.85rem; color: var(--text-dim); margin-top: 0.4rem; letter-spacing: 0.04em; font-weight: 400; }
.footer-bar {
  text-align: center;
  padding: 1.8rem 0 1rem;
  color: var(--text-muted);
  font-size: 0.75rem;
  letter-spacing: 0.08em;
  border-top: 1px solid var(--border-light);
  margin-top: 3rem;
}
hr { border-color: var(--border-light) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.2); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD ASSETS (cached)
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = [
    'year', 'quarter_num', 'gender_encoded', 'education_encoded',
    'is_national', 'is_post_revolution', 'is_covid_period',
    'is_recent', 'metric_encoded', 'gouvernorat_encoded', 'chomscore'
]

@st.cache_resource
def load_models():
    reg = pickle.load(open('models/xgboost_regressor.pkl', 'rb'))
    clf = pickle.load(open('models/xgboost_classifier.pkl', 'rb'))
    le  = pickle.load(open('models/label_encoder_gouvernorat.pkl', 'rb'))
    return reg, clf, le

@st.cache_data
def load_chomscore_table():
    cs = pd.read_csv('models/chomscore_table.csv', encoding='latin1')
    cs.columns = [c.strip().lower() for c in cs.columns]
    # build lookup: gouvernorat -> chomscore
    lookup = {}
    for _, row in cs.iterrows():
        lookup[str(row['gouvernorat']).strip()] = float(row['chomscore'])
    return cs, lookup

@st.cache_data
def load_history():
    df = pd.read_csv('tunisia_unemployment_4datasets_augmented.csv')
    return df

@st.cache_resource
def load_lstm_assets():
    model = load_model('models/lstm_model.h5')
    scaler_X = pickle.load(open('models/lstm_scaler_X.pkl', 'rb'))
    scaler_y = pickle.load(open('models/lstm_scaler_y.pkl', 'rb'))
    config = pickle.load(open('models/lstm_config.pkl', 'rb'))
    return model, scaler_X, scaler_y, config

@st.cache_data
def load_lstm_data():
    ts_master = pd.read_csv('models/ts_master.csv')
    forecast_df = pd.read_csv('models/lstm_forecast_2026_2027.csv')
    return ts_master, forecast_df


# ─────────────────────────────────────────────────────────────────────────────
# BOOT
# ─────────────────────────────────────────────────────────────────────────────
MODEL_OK = False
MODEL_ERR = ''
reg = clf = le = None

# ── Pre-load Groq API key (auto-fills the chatbot without manual entry) ──
if "groq_key" not in st.session_state:
    st.session_state["groq_key"] = os.getenv("GROQ_API_KEY", "")

# ── Global Session State Variables ──
if "global_gov" not in st.session_state:
    st.session_state["global_gov"] = "Tunis"
if "global_gender" not in st.session_state:
    st.session_state["global_gender"] = "Total"
if "global_edu" not in st.session_state:
    st.session_state["global_edu"] = "Higher Education"
if "global_year" not in st.session_state:
    st.session_state["global_year"] = 2024
if "global_quarter" not in st.session_state:
    st.session_state["global_quarter"] = "Q1 (Jan–Mar)"
if "_scanner_detected_age" not in st.session_state:
    st.session_state["_scanner_detected_age"] = None

try:
    reg, clf, le = load_models()
    MODEL_OK = True
except Exception as e:
    MODEL_ERR = str(e)

cs_df, cs_lookup = load_chomscore_table()
hist_df = load_history()

# LE classes → display names (strip 'national')
if le is not None:
    GOUVERNORATS = [g for g in le.classes_.tolist() if g != 'national']
else:
    GOUVERNORATS = [
        "Ben Arous","Bizerte","Béja","Gabès","Gafsa","Jendouba",
        "Kairouan","Kasserine","Kef","Kébili","L'Ariana","Mahdia",
        "Manouba","Medenine","Monastir","Nabeul","Sfax","Sidi Bouzid",
        "Siliana","Sousse","Tataouine","Tozeur","Tunis","Zaghouan"
    ]

RISK_LABEL = {0: "Low", 1: "Moderate", 2: "Critical"}
RISK_BADGE = {
    0: "<span class='badge-low'>🟢 Low Risk</span>",
    1: "<span class='badge-mod'>🟡 Moderate Risk</span>",
    2: "<span class='badge-crit'>🔴 Critical Risk</span>",
}
RISK_COLOR = {0: "#4ade80", 1: "#fbbf24", 2: "#f87171"}
CARD_CLASS = {0: "card-low", 1: "card-mod", 2: "card-crit"}

PLOTLY_BASE = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#64748b', family='Inter', size=11),
    margin=dict(t=28, b=8, l=8, r=8),
)
CHART_CFG = {'displayModeBar': False}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: get chomscore for a gouvernorat
# ─────────────────────────────────────────────────────────────────────────────
def get_chomscore(gov: str) -> float:
    """Try an exact lookup then fuzzy on first word."""
    if gov in cs_lookup:
        return cs_lookup[gov]
    # Try stripping accents via simple mapping
    for k, v in cs_lookup.items():
        if k.lower().replace("'", "").replace(" ", "") == gov.lower().replace("'", "").replace(" ", ""):
            return v
    return 50.0  # fallback

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def predict(year, quarter_num, gender_encoded, education_encoded,
            gouvernorat_encoded, chomscore):
    # metric_encoded=1 → rate_pct  (= unemployment rate %)
    # metric_encoded=0 → count_thousands (raw count, NOT a percentage!)
    is_national        = 0
    is_post_revolution = 1 if year > 2010 else 0
    is_covid_period    = 1 if year in [2020, 2021] else 0
    is_recent          = 1 if year >= 2022 else 0
    metric_encoded     = 1   # rate_pct

    X = pd.DataFrame([{
        'year':               year,
        'quarter_num':        quarter_num,
        'gender_encoded':     gender_encoded,
        'education_encoded':  education_encoded,
        'is_national':        is_national,
        'is_post_revolution': is_post_revolution,
        'is_covid_period':    is_covid_period,
        'is_recent':          is_recent,
        'metric_encoded':     metric_encoded,
        'gouvernorat_encoded': gouvernorat_encoded,
        'chomscore':          chomscore,
    }], columns=FEATURES)

    raw_value  = float(reg.predict(X)[0])
    # Clamp to realistic unemployment rate range [0 – 60 %]
    pred_value = float(np.clip(raw_value, 0.0, 60.0))
    risk_class = int(clf.predict(X)[0])
    return pred_value, risk_class

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:0.8rem 0 0.5rem;'>
      <div style='font-size:1.35rem;font-weight:800;color:#e2e8f0;letter-spacing:-0.01em;'>
        🇹🇳 TunisChomPredict
      </div>
      <div style='font-size:0.67rem;color:#334155;letter-spacing:0.1em;text-transform:uppercase;margin-top:3px;'>
        Graduate Unemployment · Tunisia
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # ── Model status ──
    if MODEL_OK:
        st.markdown("<div style='font-size:0.68rem;color:#4ade80;'>✅ Models loaded successfully</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='font-size:0.68rem;color:#f87171;'>❌ Model error: {MODEL_ERR[:80]}</div>",
                    unsafe_allow_html=True)
    st.divider()

    st.markdown("<span class='label-sm'>📍 Gouvernorat</span>", unsafe_allow_html=True)
    gouvernorat = st.selectbox("Gouvernorat", GOUVERNORATS, key="global_gov", label_visibility="collapsed")

    st.markdown("<span class='label-sm'>👤 Gender</span>", unsafe_allow_html=True)
    gender_map = {"Total": 0, "Male": 1, "Female": 2}
    gender_sel = st.selectbox("Gender", list(gender_map.keys()), key="global_gender", label_visibility="collapsed")
    gender_encoded = gender_map[gender_sel]

    st.markdown("<span class='label-sm'>🎓 Education Level</span>", unsafe_allow_html=True)
    edu_map = {"All Levels": 0, "Higher Education": 1}
    edu_sel = st.selectbox("Education", list(edu_map.keys()), key="global_edu", label_visibility="collapsed")
    education_encoded = edu_map[edu_sel]

    st.markdown("<span class='label-sm'>📅 Year</span>", unsafe_allow_html=True)
    year = st.slider("Year", min_value=2007, max_value=2026, key="global_year", label_visibility="collapsed")

    st.markdown("<span class='label-sm'>📆 Quarter</span>", unsafe_allow_html=True)
    quarter_map = {"Q1 (Jan–Mar)": 1, "Q2 (Apr–Jun)": 2, "Q3 (Jul–Sep)": 3, "Q4 (Oct–Dec)": 4}
    quarter_sel = st.selectbox("Quarter", list(quarter_map.keys()), key="global_quarter", label_visibility="collapsed")
    quarter_num = quarter_map[quarter_sel]

    st.divider()

    # Auto-derived flags info
    is_post  = 1 if year > 2010 else 0
    is_covid = 1 if year in [2020, 2021] else 0
    is_rec   = 1 if year >= 2022 else 0
    st.markdown(f"""
    <div style='font-size:0.70rem;color:#64748b;line-height:1.9;'>
      <b style='color:#94a3b8;'>Auto-derived flags</b><br/>
      Post-Revolution &nbsp;→ <code style='color:#3ecf8e;'>{is_post}</code><br/>
      COVID Period &nbsp;&nbsp;&nbsp;&nbsp;→ <code style='color:#3ecf8e;'>{is_covid}</code><br/>
      Recent (≥2022) &nbsp;&nbsp;→ <code style='color:#3ecf8e;'>{is_rec}</code><br/>
      Scope &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;→ <code style='color:#3ecf8e;'>Regional</code>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("""
    <div style='font-size:0.62rem;color:#1e293b;line-height:1.7;'>
      Source: INS Tunisia · Dataset augmented<br/>
      Models: XGBoost Regressor + Classifier
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE
# ─────────────────────────────────────────────────────────────────────────────
gov_chomscore = get_chomscore(gouvernorat)

if le is not None:
    classes_list = le.classes_.tolist()
    gov_enc = classes_list.index(gouvernorat) if gouvernorat in classes_list else 0
else:
    gov_enc = 0

if MODEL_OK:
    pred_value, risk_class = predict(
        year, quarter_num, gender_encoded, education_encoded,
        gov_enc, gov_chomscore
    )
else:
    # Heuristic fallback
    pred_value = gov_chomscore / 100 * 35
    risk_class = 2 if gov_chomscore > 70 else (1 if gov_chomscore > 40 else 0)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_xgb, tab_lstm, tab_scanner, tab_chat = st.tabs([
    "🎯 XGBoost Risk Dashboard",
    "📈 LSTM Forecast",
    "📷 Smart Scanner",
    "🤖 AI Advisor",
])

with tab_xgb:

    # ─────────────────────────────────────────────────────────────────────────────
    # HEADER
    # ─────────────────────────────────────────────────────────────────────────────
    col_h1, col_h2 = st.columns([3, 1.1])
    with col_h1:
        st.markdown(f"""
        <div class='hero-title'>Graduate Unemployment <span class='hl'>Risk</span> Dashboard</div>
        <div class='hero-sub'>
          🇹🇳 {gouvernorat.upper()} &nbsp;·&nbsp; {gender_sel.upper()} &nbsp;·&nbsp;
          {edu_sel.upper()} &nbsp;·&nbsp; {year} Q{quarter_num}
        </div>
        """, unsafe_allow_html=True)

    with col_h2:
        rc = RISK_COLOR[risk_class]
        st.markdown(f"""
        <div style='text-align:right;'>
          <div style='font-size:0.62rem;letter-spacing:0.12em;color:#334155;text-transform:uppercase;'>Predicted Unemployment Rate</div>
          <div class='val-display' style='color:{rc};'>{pred_value:.1f}<span style='font-size:1.4rem;'>%</span></div>
          <div style='margin-top:6px;'>{RISK_BADGE[risk_class]}</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────────
    # KPI CARDS — 3 main metrics
    # ─────────────────────────────────────────────────────────────────────────────
    k1, k2, k3 = st.columns(3)
    with k1:
        # Tunisia national unemployment baseline ≈ 16 – 17 %  (INS 2024)
        BASELINE_RATE = 16.5
        delta_pp = pred_value - BASELINE_RATE
        st.metric(
            "📊 Predicted Unemployment Rate",
            f"{pred_value:.1f}%",
            delta=f"{delta_pp:+.1f} pp vs national baseline ({BASELINE_RATE}%)",
            delta_color="inverse",
        )
    with k2:
        risk_icons = {0: "🟢", 1: "🟡", 2: "🔴"}
        st.metric(
            "🎯 Risk Category",
            f"{risk_icons[risk_class]} {RISK_LABEL[risk_class]}",
            delta=f"XGBoost classifier · class {risk_class}/2",
            delta_color="off",
        )
    with k3:
        cs_nat_mean = float(cs_df[cs_df['gouvernorat'] != 'national']['chomscore'].mean())
        delta_cs = gov_chomscore - cs_nat_mean
        st.metric(
            "📈 ChomScore",
            f"{gov_chomscore:.1f} / 100",
            delta=f"{delta_cs:+.1f} vs national avg ({cs_nat_mean:.1f})",
            delta_color="inverse",
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────────
    # RISK INSIGHT CARD
    # ─────────────────────────────────────────────────────────────────────────────
    # Relocation targets: exclude current gouvernorat from the list
    _reloc_targets = [g for g in ['Tunis','Sfax',"L'Ariana",'Ben Arous','Sousse'] if g != gouvernorat]
    _reloc_str = ', '.join(_reloc_targets)

    insights = {
        0: {
            "title": "🟢 Low Unemployment Risk",
            "body": f"""<b>{gouvernorat}</b> shows a <b>low unemployment risk</b> profile for
    <b>{gender_sel}</b> graduates with <b>{edu_sel}</b> in <b>{year}</b>.<br/>
    XGBoost predicted rate: <b>{pred_value:.1f}%</b>
    (model trained on rate_pct metric, range 8.8–34.7%)
    · ChomScore: <b>{gov_chomscore:.1f}/100</b>
    <ul>
      <li>Target high-growth sectors: digital services, fintech, renewable energy, agritech</li>
      <li>Build trilingual portfolio (Arabic / French / English) on GitHub + LinkedIn</li>
      <li>Apply to international VIE programs (France, Germany, Canada)</li>
      <li>Leverage Upwork / Toptal – Tunisia's cost advantage in freelance markets</li>
    </ul>
    """
        },
        1: {
            "title": "🟡 Moderate Unemployment Risk",
            "body": f"""<b>{gouvernorat}</b> shows a <b>moderate unemployment risk</b> for
    <b>{gender_sel}</b> graduates with <b>{edu_sel}</b> in <b>{year}</b>.<br/>
    XGBoost predicted rate: <b>{pred_value:.1f}%</b>
    · ChomScore: <b>{gov_chomscore:.1f}/100</b>
    <ul>
      <li>Short-cycle IT certifications: AWS Cloud Practitioner, Meta Front-End Developer</li>
      <li>ANETI job placement centers — free coaching + employer matching</li>
      <li>Explore opportunities in: {_reloc_str}</li>
      <li>Vocational tourism &amp; hospitality programs (6–12 months) — ONTT accredited</li>
    </ul>
    """
        },
        2: {
            "title": "🔴 Critical Unemployment Risk",
            "body": f"""<b>{gouvernorat}</b> shows a <b>critical unemployment risk</b> for
    <b>{gender_sel}</b> graduates with <b>{edu_sel}</b> in <b>{year}</b>.<br/>
    XGBoost predicted rate: <b>{pred_value:.1f}%</b>
    · ChomScore: <b>{gov_chomscore:.1f}/100</b>
    <ul>
      <li>Entrepreneurship grants → BFPME micro-loans, FONAPRAM startup fund</li>
      <li>Relocate job search to: {_reloc_str}</li>
      <li>CISCO NetAcad / AWS / Meta certifications for rapid IT entry</li>
      <li>Public sector exam preparation (concours nationaux) — additional pathway</li>
    </ul>
    """
        },
    }

    ins = insights[risk_class]
    st.markdown(f"""
    <div class='card {CARD_CLASS[risk_class]}'>
      <div style='font-size:1.05rem;font-weight:700;margin-bottom:.5rem;'>{ins['title']}</div>
      <div style='font-size:0.84rem;line-height:1.75;color:#cbd5e1;'>
        {ins['body']}
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────────
    # CHARTS ROW 1: Bar chart all gouvernorats ChomScore + Line chart history
    # ─────────────────────────────────────────────────────────────────────────────
    col_a, col_b = st.columns([1.2, 1])

    # ── Chart A: ChomScore for all gouvernorats ──
    with col_a:
        st.markdown("<span class='label-sm'>📊 ChomScore — All Gouvernorats</span>", unsafe_allow_html=True)
        bar_df = cs_df[cs_df['gouvernorat'] != 'national'].copy()
        bar_df = bar_df.sort_values('chomscore', ascending=True)

        colors_bar = [
            '#3ecf8e' if g == gouvernorat
            else ('#ef4444' if s > 94 else '#1e3a5f')
            for g, s in zip(bar_df['gouvernorat'], bar_df['chomscore'])
        ]

        fig_bar = go.Figure(go.Bar(
            x=bar_df['chomscore'].round(1),
            y=bar_df['gouvernorat'],
            orientation='h',
            marker=dict(color=colors_bar, line=dict(color='rgba(0,0,0,0)', width=0)),
            text=bar_df['chomscore'].round(1),
            textposition='outside',
            textfont=dict(color='#64748b', size=9),
        ))
        nat_mean = float(cs_df[cs_df['gouvernorat'] != 'national']['chomscore'].mean())
        fig_bar.add_vline(
            x=nat_mean,
            line=dict(color='#6366f1', width=1.5, dash='dot'),
            annotation_text=f'Mean {nat_mean:.1f}',
            annotation_font=dict(color='#6366f1', size=9),
        )
        fig_bar.update_layout(
            **{**PLOTLY_BASE, 'margin': dict(t=20, b=8, l=8, r=55)},
            height=max(400, len(bar_df) * 18),
            xaxis=dict(gridcolor='#1e2d3d', range=[0, 115], zeroline=False),
            yaxis=dict(gridcolor='rgba(0,0,0,0)', tickfont=dict(size=10)),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, width='stretch', config=CHART_CFG)

    # ── Chart B: Historical unemployment trend for selected gouvernorat ──
    with col_b:
        st.markdown(
            f"<span class='label-sm'>📈 Historical Trend · {gouvernorat} (Gender = Total)</span>",
            unsafe_allow_html=True,
        )
        # Filter: selected gouvernorat, gender = total (0), metric = rate_pct
        trend = hist_df[
            (hist_df['gouvernorat'] == gouvernorat) &
            (hist_df['gender_encoded'] == 0) &
            (hist_df['metric'] == 'rate_pct')
        ].copy()

        if trend.empty:
            # Try without metric filter
            trend = hist_df[
                (hist_df['gouvernorat'] == gouvernorat) &
                (hist_df['gender_encoded'] == 0)
            ].copy()

        if not trend.empty:
            trend = trend.sort_values('year')
            trend_agg = trend.groupby('year')['value'].mean().reset_index()

            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                x=trend_agg['year'],
                y=trend_agg['value'],
                mode='lines+markers',
                name=gouvernorat,
                line=dict(color='#3ecf8e', width=2.5),
                marker=dict(size=6, color='#3ecf8e',
                            line=dict(color='#07090f', width=1.5)),
                fill='tozeroy',
                fillcolor='rgba(62,207,142,0.07)',
                hovertemplate='%{x}: %{y:.1f}%<extra></extra>',
            ))
            # Highlight selected year
            yr_val = trend_agg[trend_agg['year'] == year]['value']
            if not yr_val.empty:
                fig_line.add_trace(go.Scatter(
                    x=[year], y=[float(yr_val.iloc[0])],
                    mode='markers',
                    name=f'Selected ({year})',
                    marker=dict(size=12, color='#f59e0b', symbol='diamond',
                                line=dict(color='#07090f', width=2)),
                ))
            fig_line.update_layout(
                **PLOTLY_BASE,
                height=400,
                xaxis=dict(gridcolor='#1e2d3d', zeroline=False,
                           dtick=2, tickangle=-45),
                yaxis=dict(gridcolor='#1e2d3d', zeroline=False,
                           title=dict(text='Rate (%)', font=dict(size=10))),
                legend=dict(orientation='h', y=-0.18, font=dict(size=10)),
                showlegend=True,
            )
        else:
            fig_line = go.Figure()
            fig_line.add_annotation(
                text=f"No historical data for {gouvernorat}",
                xref="paper", yref="paper", x=0.5, y=0.5,
                showarrow=False, font=dict(color='#64748b', size=13),
            )
            fig_line.update_layout(**PLOTLY_BASE, height=400)

        st.plotly_chart(fig_line, width='stretch', config=CHART_CFG)

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────────
    # CHARTS ROW 2: Risk class probability gauge + Gender comparison bar
    # ─────────────────────────────────────────────────────────────────────────────
    col_c, col_d = st.columns(2)

    # ── Gauge: ChomScore vs thresholds ──
    with col_c:
        st.markdown("<span class='label-sm'>🎯 ChomScore Gauge</span>", unsafe_allow_html=True)
        gauge_color = RISK_COLOR[risk_class]
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=gov_chomscore,
            number={'suffix': '/100', 'font': {'color': '#e2e8f0', 'family': 'JetBrains Mono', 'size': 34}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#1e2d3d', 'tickwidth': 1},
                'bar': {'color': gauge_color, 'thickness': 0.25},
                'bgcolor': '#0d1117',
                'bordercolor': '#1e2d3d',
                'steps': [
                    {'range': [0, 40],   'color': 'rgba(74,222,128,0.07)'},
                    {'range': [40, 70],  'color': 'rgba(251,191,36,0.06)'},
                    {'range': [70, 100], 'color': 'rgba(248,113,113,0.09)'},
                ],
                'threshold': {
                    'line': {'color': '#6366f1', 'width': 2},
                    'thickness': 0.8,
                    'value': nat_mean,
                },
            },
        ))
        fig_gauge.update_layout(**PLOTLY_BASE, height=280)
        st.plotly_chart(fig_gauge, width='stretch', config=CHART_CFG)

    # ── Bar: predicted value across genders for current gouvernorat/year ──
    with col_d:
        st.markdown(
            f"<span class='label-sm'>👥 Predicted Rate by Gender · {gouvernorat} {year}</span>",
            unsafe_allow_html=True,
        )
        if MODEL_OK:
            genders_display = ["Total", "Male", "Female"]
            gen_preds = []
            for g_enc, g_label in enumerate(genders_display):
                pv, _ = predict(year, quarter_num, g_enc, education_encoded, gov_enc, gov_chomscore)
                gen_preds.append({'Gender': g_label, 'Rate (%)': round(pv, 2)})
            gen_df = pd.DataFrame(gen_preds)
            colors_gen = ['#3ecf8e', '#6366f1', '#f59e0b']
            fig_gen = go.Figure(go.Bar(
                x=gen_df['Gender'],
                y=gen_df['Rate (%)'],
                marker=dict(
                    color=colors_gen,
                    line=dict(color='rgba(0,0,0,0)', width=0),
                ),
                text=gen_df['Rate (%)'].apply(lambda v: f'{v:.2f}%'),
                textposition='outside',
                textfont=dict(color='#94a3b8', size=11),
            ))
            fig_gen.update_layout(
                **PLOTLY_BASE,
                height=280,
                yaxis=dict(gridcolor='#1e2d3d', zeroline=False),
                xaxis=dict(gridcolor='rgba(0,0,0,0)'),
                showlegend=False,
            )
            st.plotly_chart(fig_gen, width='stretch', config=CHART_CFG)
        else:
            st.info("Models not loaded — gender comparison unavailable.")

    st.divider()

    # ═════════════════════════════════════════════════════════════════════════════
    # 🗺️  CHOROPLETH BUBBLE MAP — ChomScore by Gouvernorat
    # ═════════════════════════════════════════════════════════════════════════════
    st.markdown("<span class='label-sm'>🗺️ Tunisia ChomScore Map — Regional Risk Overview</span>",
                unsafe_allow_html=True)

    # Approximate centroids for Tunisia's 24 gouvernorats
    GOV_COORDS = {
        "Tunis":       (36.819,  10.166),
        "Sfax":        (34.740,  10.760),
        "Sousse":      (35.825,  10.641),
        "Monastir":    (35.783,  10.826),
        "Nabeul":      (36.456,  10.738),
        "L'Ariana":    (36.867,  10.165),
        "Ben Arous":   (36.750,  10.226),
        "Manouba":     (36.809,  10.001),
        "Bizerte":     (37.274,   9.874),
        "Béja":        (36.726,   9.182),
        "Jendouba":    (36.501,   8.781),
        "Kef":         (36.183,   8.715),
        "Siliana":     (36.085,   9.374),
        "Zaghouan":    (36.403,  10.143),
        "Kairouan":    (35.678,  10.097),
        "Kasserine":   (35.172,   8.831),
        "Sidi Bouzid": (35.038,   9.485),
        "Mahdia":      (35.503,  11.062),
        "Gabès":       (33.888,  10.098),
        "Medenine":    (33.340,  10.506),
        "Gafsa":       (34.417,   8.783),
        "Tozeur":      (33.920,   8.134),
        "Kébili":      (33.703,   8.969),
        "Tataouine":   (32.930,  10.452),
    }

    # Build map dataframe — match cs_df gouvernorat names to coord dict with fuzzy fallback
    map_rows = []
    for _, row in cs_df[cs_df['gouvernorat'] != 'national'].iterrows():
        g_raw = str(row['gouvernorat']).strip()
        coords = None
        # Exact match first
        if g_raw in GOV_COORDS:
            coords = GOV_COORDS[g_raw]
        else:
            # Fuzzy: strip accents/apostrophes
            g_key = g_raw.lower().replace("'", "").replace(" ", "")
            for k, v in GOV_COORDS.items():
                if k.lower().replace("'", "").replace(" ", "") == g_key:
                    coords = v
                    break
        if coords:
            score = float(row['chomscore'])
            risk  = str(row.get('risk', 'Low Risk'))
            # Compute predicted rate for this gouvernorat at current sidebar settings
            if MODEL_OK and g_raw in [g for g in le.classes_.tolist() if g != 'national']:
                cl = le.classes_.tolist()
                ge = cl.index(g_raw) if g_raw in cl else 0
                _cs = get_chomscore(g_raw)
                _pv, _rc = predict(year, quarter_num, gender_encoded, education_encoded, ge, _cs)
            else:
                _pv, _rc = score / 100 * 25, (2 if score > 70 else (1 if score > 40 else 0))
            map_rows.append({
                'Gouvernorat': g_raw,
                'lat': coords[0],
                'lon': coords[1],
                'ChomScore': score,
                'PredRate': round(_pv, 1),
                'Risk': risk,
                'RiskClass': _rc,
                'IsSelected': g_raw == gouvernorat,
            })

    map_df = pd.DataFrame(map_rows)

    if not map_df.empty:
        # Color by risk class
        _color_map = {0: '#4ade80', 1: '#fbbf24', 2: '#f87171'}
        map_df['Color']    = map_df['RiskClass'].map(_color_map).fillna('#64748b')
        map_df['Size']     = map_df['ChomScore'].apply(lambda s: max(s * 0.6, 8))
        map_df['Opacity']  = map_df['IsSelected'].apply(lambda x: 1.0 if x else 0.72)

        fig_map = go.Figure()

        # Non-selected gouvernorats
        for rc_val, rc_label, rc_col in [(0,'Low','#4ade80'),(1,'Moderate','#fbbf24'),(2,'Critical','#f87171')]:
            sub = map_df[(map_df['RiskClass'] == rc_val) & (~map_df['IsSelected'])]
            if not sub.empty:
                fig_map.add_trace(go.Scattergeo(
                    lat=sub['lat'], lon=sub['lon'],
                    mode='markers+text',
                    name=f'{rc_label} Risk',
                    marker=dict(
                        size=sub['Size'],
                        color=rc_col,
                        opacity=0.70,
                        line=dict(color='#07090f', width=1),
                    ),
                    text=sub['Gouvernorat'],
                    textposition='top center',
                    textfont=dict(size=8, color='#94a3b8'),
                    customdata=sub[['ChomScore','PredRate','Risk']].values,
                    hovertemplate=(
                        '<b>%{text}</b><br>'
                        'ChomScore: %{customdata[0]:.1f}/100<br>'
                        'Predicted Rate: %{customdata[1]:.1f}%<br>'
                        'Risk: %{customdata[2]}<extra></extra>'
                    ),
                ))

        # Selected gouvernorat — highlighted on top
        sel = map_df[map_df['IsSelected']]
        if not sel.empty:
            fig_map.add_trace(go.Scattergeo(
                lat=sel['lat'], lon=sel['lon'],
                mode='markers+text',
                name=f'▶ {gouvernorat}',
                marker=dict(
                    size=sel['Size'] * 1.6,
                    color='#ffffff',
                    opacity=1.0,
                    symbol='star',
                    line=dict(color=RISK_COLOR[risk_class], width=3),
                ),
                text=sel['Gouvernorat'],
                textposition='top center',
                textfont=dict(size=10, color='#e2e8f0', family='Inter'),
                customdata=sel[['ChomScore','PredRate','Risk']].values,
                hovertemplate=(
                    '<b>★ %{text}</b> (selected)<br>'
                    'ChomScore: %{customdata[0]:.1f}/100<br>'
                    'Predicted Rate: %{customdata[1]:.1f}%<br>'
                    'Risk: %{customdata[2]}<extra></extra>'
                ),
            ))

        fig_map.update_geos(
            visible=True,
            resolution=50,
            scope='africa',
            showcoastlines=True, coastlinecolor='#1e2d3d',
            showland=True,       landcolor='#0d1117',
            showocean=True,      oceancolor='#07090f',
            showlakes=False,
            showcountries=True,  countrycolor='#1e2d3d',
            showsubunits=False,
            center=dict(lat=34.0, lon=9.5),
            projection_scale=5.5,
            lataxis_range=[30.0, 38.5],
            lonaxis_range=[7.0,  12.5],
            bgcolor='rgba(0,0,0,0)',
            framecolor='#1e2d3d',
        )
        fig_map.update_layout(
            **{**PLOTLY_BASE, 'margin': dict(t=10, b=5, l=5, r=5)},
            height=460,
            geo=dict(bgcolor='rgba(0,0,0,0)'),
            legend=dict(
                orientation='v', x=1.01, y=0.98,
                font=dict(size=10), bgcolor='rgba(13,17,23,0.85)',
                bordercolor='#1e2d3d', borderwidth=1,
            ),
            showlegend=True,
        )
        st.plotly_chart(fig_map, width='stretch', config=CHART_CFG)

        st.caption(
            "Bubble size ∝ ChomScore · Color = XGBoost risk class · ★ = selected gouvernorat  "
            "· 🟢 Low  🟡 Moderate  🔴 Critical"
        )

    st.divider()

    # ═════════════════════════════════════════════════════════════════════════════
    # 📊 FEATURE IMPORTANCE — Regressor & Classifier
    # ═════════════════════════════════════════════════════════════════════════════
    st.markdown("<span class='label-sm'>📊 Feature Importance — XGBoost Models</span>",
                unsafe_allow_html=True)

    FEAT_LABELS = {
        'year':               'Year',
        'quarter_num':        'Quarter',
        'gender_encoded':     'Gender',
        'education_encoded':  'Education Level',
        'is_national':        'Is National',
        'is_post_revolution': 'Post-Revolution Flag',
        'is_covid_period':    'COVID Period Flag',
        'is_recent':          'Recent Period (≥2022)',
        'metric_encoded':     'Metric Type',
        'gouvernorat_encoded':'Gouvernorat (Region)',
        'chomscore':          'ChomScore Index',
    }

    if MODEL_OK:
        col_fi1, col_fi2 = st.columns(2)

        def _importance_fig(model_obj, title, bar_color):
            imps = model_obj.feature_importances_
            fi_df = pd.DataFrame({
                'Feature': [FEAT_LABELS.get(f, f) for f in FEATURES],
                'Importance': imps,
            }).sort_values('Importance', ascending=True)

            # Highlight gouvernorat and chomscore
            colors_fi = [
                '#f59e0b' if 'Gouvernorat' in f or 'ChomScore' in f
                else bar_color
                for f in fi_df['Feature']
            ]

            fig_fi = go.Figure(go.Bar(
                x=fi_df['Importance'],
                y=fi_df['Feature'],
                orientation='h',
                marker=dict(color=colors_fi, line=dict(color='rgba(0,0,0,0)')),
                text=fi_df['Importance'].apply(lambda v: f'{v:.3f}'),
                textposition='outside',
                textfont=dict(size=9, color='#64748b'),
            ))
            fig_fi.update_layout(
                **{**PLOTLY_BASE, 'margin': dict(t=28, b=8, l=8, r=50)},
                title=dict(text=title, font=dict(size=12, color='#94a3b8'), x=0),
                height=340,
                xaxis=dict(gridcolor='#1e2d3d', zeroline=False, range=[0, max(imps)*1.25]),
                yaxis=dict(tickfont=dict(size=10)),
                showlegend=False,
            )
            return fig_fi

        with col_fi1:
            st.plotly_chart(
                _importance_fig(reg, 'XGBoost Regressor — Rate Prediction', '#3ecf8e'),
                width='stretch', config=CHART_CFG
            )
        with col_fi2:
            st.plotly_chart(
                _importance_fig(clf, 'XGBoost Classifier — Risk Category', '#6366f1'),
                width='stretch', config=CHART_CFG
            )

        # Research answer
        reg_imps = dict(zip(FEATURES, reg.feature_importances_))
        clf_imps = dict(zip(FEATURES, clf.feature_importances_))
        gov_reg = reg_imps['gouvernorat_encoded']
        gen_reg = reg_imps['gender_encoded']
        gov_clf = clf_imps['gouvernorat_encoded']
        gen_clf = clf_imps['gender_encoded']

        if gov_reg > gen_reg:
            finding = f"🏛️ <b>Gouvernorat</b> outweighs Gender in the regressor ({gov_reg:.3f} vs {gen_reg:.3f}) — geography is the stronger predictor."
        else:
            finding = f"👤 <b>Gender</b> outweighs Gouvernorat in the regressor ({gen_reg:.3f} vs {gov_reg:.3f}) — demographic factor is stronger."

        st.markdown(f"""
        <div class='card' style='padding:1rem 1.4rem;margin-top:.5rem;'>
          <div style='font-size:0.78rem;color:#94a3b8;line-height:1.8;'>
            <b style='color:#e2e8f0;'>Research Finding</b> (Proposal §4 — Feature Importance)<br/>
            Regressor → Gouvernorat: <code style='color:#f59e0b'>{gov_reg:.3f}</code> &nbsp;|&nbsp;
            Gender: <code style='color:#6366f1'>{gen_reg:.3f}</code><br/>
            Classifier → Gouvernorat: <code style='color:#f59e0b'>{gov_clf:.3f}</code> &nbsp;|&nbsp;
            Gender: <code style='color:#6366f1'>{gen_clf:.3f}</code><br/>
            {finding}
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("Models not loaded — feature importance unavailable.")

    st.divider()

    # ═════════════════════════════════════════════════════════════════════════════
    # 📅  2026 QUARTERLY FORECAST — selected gouvernorat
    # ═════════════════════════════════════════════════════════════════════════════
    st.markdown(
        f"<span class='label-sm'>📅 2026 Quarterly Forecast · {gouvernorat} · {gender_sel} · {edu_sel}</span>",
        unsafe_allow_html=True,
    )

    if MODEL_OK:
        forecast_rows = []
        for q in [1, 2, 3, 4]:
            pv, rc = predict(2026, q, gender_encoded, education_encoded, gov_enc, gov_chomscore)
            forecast_rows.append({
                'Quarter': f'Q{q} 2026',
                'Predicted Rate (%)': round(pv, 2),
                'Risk Class': rc,
                'Risk Label': RISK_LABEL[rc],
                'Risk Color': RISK_COLOR[rc],
            })
        fc_df = pd.DataFrame(forecast_rows)

        col_fc1, col_fc2 = st.columns([1.6, 1])

        with col_fc1:
            # Line chart with colored markers per risk
            fig_fc = go.Figure()
            # Shaded area under line
            fig_fc.add_trace(go.Scatter(
                x=fc_df['Quarter'],
                y=fc_df['Predicted Rate (%)'],
                mode='lines',
                line=dict(color='#6366f1', width=2.5),
                fill='tozeroy',
                fillcolor='rgba(99,102,241,0.07)',
                showlegend=False,
            ))
            # Colored markers per risk class
            for rc_val, rc_col, rc_lbl in [(0,'#4ade80','Low'),(1,'#fbbf24','Moderate'),(2,'#f87171','Critical')]:
                sub = fc_df[fc_df['Risk Class'] == rc_val]
                if not sub.empty:
                    fig_fc.add_trace(go.Scatter(
                        x=sub['Quarter'],
                        y=sub['Predicted Rate (%)'],
                        mode='markers+text',
                        name=f'{rc_lbl} Risk',
                        marker=dict(size=14, color=rc_col,
                                    line=dict(color='#07090f', width=2)),
                        text=sub['Predicted Rate (%)'].apply(lambda v: f'{v:.1f}%'),
                        textposition='top center',
                        textfont=dict(size=11, color=rc_col),
                    ))
            # National baseline
            fig_fc.add_hline(
                y=16.5,
                line=dict(color='#64748b', width=1, dash='dot'),
                annotation_text='National baseline 16.5%',
                annotation_font=dict(color='#64748b', size=9),
            )
            fig_fc.update_layout(
                **PLOTLY_BASE,
                height=300,
                xaxis=dict(gridcolor='rgba(0,0,0,0)'),
                yaxis=dict(gridcolor='#1e2d3d', zeroline=False,
                           title=dict(text='Rate (%)', font=dict(size=10)),
                           range=[0, max(fc_df['Predicted Rate (%)'].max()*1.3, 30)]),
                legend=dict(orientation='h', y=-0.22, font=dict(size=10)),
            )
            st.plotly_chart(fig_fc, width='stretch', config=CHART_CFG)

        with col_fc2:
            st.markdown("<span class='label-sm'>Forecast Summary Table</span>", unsafe_allow_html=True)
            for _, row in fc_df.iterrows():
                badge_cls = {0:'badge-low', 1:'badge-mod', 2:'badge-crit'}[row['Risk Class']]
                st.markdown(f"""
                <div style='display:flex;justify-content:space-between;align-items:center;
                            padding:0.55rem 0.9rem;border-bottom:1px solid #1e2d3d;'>
                  <span style='font-family:JetBrains Mono,monospace;font-size:0.85rem;
                               color:#94a3b8;'>{row['Quarter']}</span>
                  <span style='font-family:JetBrains Mono,monospace;font-size:1rem;
                               color:{row["Risk Color"]};font-weight:700;'>
                    {row['Predicted Rate (%)']:.1f}%
                  </span>
                  <span class='{badge_cls}' style='font-size:0.70rem;padding:2px 10px;'>
                    {row['Risk Label']}
                  </span>
                </div>
                """, unsafe_allow_html=True)

            # Average
            avg_rate = fc_df['Predicted Rate (%)'].mean()
            dominant_rc = int(fc_df['Risk Class'].mode()[0])
            dom_col = RISK_COLOR[dominant_rc]
            st.markdown(f"""
            <div style='padding:0.6rem 0.9rem;margin-top:0.4rem;
                        background:rgba(99,102,241,0.07);border-radius:8px;
                        border:1px solid rgba(99,102,241,0.2);'>
              <div style='font-size:0.65rem;color:#64748b;letter-spacing:.12em;
                          text-transform:uppercase;'>2026 Annual Average</div>
              <div style='font-size:1.5rem;font-weight:700;color:{dom_col};
                          font-family:JetBrains Mono,monospace;margin-top:2px;'>
                {avg_rate:.1f}%
              </div>
              <div style='font-size:0.72rem;color:#64748b;margin-top:2px;'>
                Dominant risk: {RISK_LABEL[dominant_rc]}
              </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("Models not loaded — 2026 forecast unavailable.")

    st.divider()

    # ─────────────────────────────────────────────────────────────────────────────
    # CHOMSCORE TABLE
    # ─────────────────────────────────────────────────────────────────────────────
    st.markdown("<span class='label-sm'>📋 ChomScore Table — All Gouvernorats</span>", unsafe_allow_html=True)
    display_cs = cs_df[cs_df['gouvernorat'] != 'national'].copy()
    display_cs = display_cs.sort_values('chomscore', ascending=False)
    display_cs['chomscore'] = display_cs['chomscore'].round(1)
    display_cs.columns = [c.capitalize() for c in display_cs.columns]
    st.dataframe(
        display_cs,
        width='stretch',
        hide_index=True,
        column_config={
            'Gouvernorat': st.column_config.TextColumn("Gouvernorat", width="medium"),
            'Chomscore': st.column_config.ProgressColumn(
                "ChomScore", min_value=0, max_value=100, format="%.1f"
            ),
            'Risk': st.column_config.TextColumn("Risk Level", width="medium"),
        },
    )

    # ─────────────────────────────────────────────────────────────────────────────
    # FOOTER
    # ─────────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class='footer-bar'>
      Student: <b>Achref Allegui</b> &nbsp;|&nbsp; GR5 DS
      &nbsp;&nbsp;·&nbsp;&nbsp;
      TunisChomPredict · Graduate Unemployment Risk · Tunisia 2026
    </div>
    """, unsafe_allow_html=True)


with tab_lstm:
    lstm_model, lstm_scaler_X, lstm_scaler_y, lstm_config = load_lstm_assets()
    ts_master, lstm_forecast = load_lstm_data()
    
    st.markdown("<div class='hero-title'>📈 LSTM <span class='hl'>Forecast</span> Model</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>Deep Learning time series prediction (2026-2027) based on quarterly sequences.</div>", unsafe_allow_html=True)
    st.divider()

    # Section 1 — Historical vs Predicted chart
    st.markdown("<span class='label-sm'>Actual vs Fitted (Historical)</span>", unsafe_allow_html=True)
    
    seq_len = 3
    features = ['gen_total','gen_male','gen_female','grad_total','grad_male','grad_female','lag1','lag2','roll3_mean','grad_gap','female_gap','qnum']
    
    X_hist = ts_master[features].values
    X_scaled = lstm_scaler_X.transform(X_hist)
    
    X_seq = []
    for i in range(len(X_scaled) - seq_len):
        X_seq.append(X_scaled[i:(i + seq_len)])
    X_seq = np.array(X_seq)
    
    fitted_scaled = lstm_model.predict(X_seq, verbose=0)
    fitted_values = lstm_scaler_y.inverse_transform(fitted_scaled).flatten()
    
    fitted_time_idx = ts_master['time_idx'].values[seq_len:]
    actual_values = ts_master['gen_total'].values[seq_len:]
    
    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        st.metric("Mean Absolute Error (MAE)", f"{lstm_config.get('mae', 0):.3f}")
    with col_l2:
        st.metric("Root Mean Squared Error (RMSE)", f"{lstm_config.get('rmse', 0):.3f}")
    with col_l3:
        st.metric("R² Score", f"{lstm_config.get('r2', 0):.3f}")
        
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=ts_master['time_idx'], y=ts_master['gen_total'],
        mode='lines', name='Actual Historical',
        line=dict(color='#6366f1', width=2.5)
    ))
    fig_hist.add_trace(go.Scatter(
        x=fitted_time_idx, y=fitted_values,
        mode='lines', name='LSTM Fitted',
        line=dict(color='#f87171', width=2, dash='dash')
    ))
    fig_hist.update_layout(
        **PLOTLY_BASE, height=350,
        xaxis=dict(gridcolor='#1e2d3d', zeroline=False, title='Time Index'),
        yaxis=dict(gridcolor='#1e2d3d', zeroline=False, title='Unemployment Rate (%)'),
        legend=dict(orientation='h', y=-0.2)
    )
    st.plotly_chart(fig_hist, width='stretch', config=CHART_CFG)
    st.divider()

    # Section 2 — 2026-2027 Forecast chart
    st.markdown("<span class='label-sm'>2026-2027 Future Forecast</span>", unsafe_allow_html=True)
    
    fig_fcst = go.Figure()
    fig_fcst.add_trace(go.Scatter(
        x=ts_master['time_idx'], y=ts_master['gen_total'],
        mode='lines', name='Historical',
        line=dict(color='#6366f1', width=2.5)
    ))
    fig_fcst.add_trace(go.Scatter(
        x=lstm_forecast['time_idx'], y=lstm_forecast['predicted_rate'],
        mode='lines+markers', name='Forecast',
        line=dict(color='#f87171', width=2.5, dash='dash'),
        hovertemplate='Quarter: %{customdata} <br>Rate: %{y:.1f}%<extra></extra>',
        customdata=lstm_forecast['quarter']
    ))
    fig_fcst.add_trace(go.Scatter(
        x=pd.concat([lstm_forecast['time_idx'], lstm_forecast['time_idx'][::-1]]),
        y=pd.concat([lstm_forecast['upper'], lstm_forecast['lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(248,113,113,0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        name='Confidence Interval'
    ))
    
    fig_fcst.add_vline(x=2025.75, line_width=2, line_dash="dot", line_color="#94a3b8")
    fig_fcst.add_annotation(x=2025.75, y=lstm_forecast['predicted_rate'].max(), text="Forecast starts", showarrow=False, xanchor="left", xshift=10, font=dict(color="#94a3b8"))
    
    fig_fcst.update_layout(
        **PLOTLY_BASE, height=350,
        xaxis=dict(gridcolor='#1e2d3d', zeroline=False, title='Time Index'),
        yaxis=dict(gridcolor='#1e2d3d', zeroline=False, title='Unemployment Rate (%)'),
        legend=dict(orientation='h', y=-0.2)
    )
    st.plotly_chart(fig_fcst, width='stretch', config=CHART_CFG)
    st.divider()
    
    # Section 3 — Forecast Table
    st.markdown("<span class='label-sm'>Forecast Details Table</span>", unsafe_allow_html=True)
    
    def color_rate(val):
        color = '#4ade80' # green
        if val >= 20: color = '#f87171' # red
        elif val >= 15: color = '#fbbf24' # orange
        return f'color: {color}; font-weight: bold;'
        
    disp_df = lstm_forecast[['quarter', 'predicted_rate', 'lower', 'upper']].copy()
    disp_df.columns = ['Quarter', 'Predicted Rate (%)', 'Lower CI', 'Upper CI']
    
    styled_df = disp_df.style.map(color_rate, subset=['Predicted Rate (%)'])\
                           .format({'Predicted Rate (%)': "{:.2f}", 'Lower CI': "{:.2f}", 'Upper CI': "{:.2f}"})
                           
    st.dataframe(styled_df, use_container_width=True, hide_index=True)
    st.divider()

    # Section 4 — Gender Breakdown Forecast
    st.markdown("<span class='label-sm'>Gender Breakdown Forecast (Estimated)</span>", unsafe_allow_html=True)
    
    last_hist = ts_master.iloc[-1]
    male_ratio = last_hist['gen_male'] / last_hist['gen_total']
    female_ratio = last_hist['gen_female'] / last_hist['gen_total']
    
    gb_df = lstm_forecast.copy()
    gb_df['male_forecast'] = gb_df['predicted_rate'] * male_ratio
    gb_df['female_forecast'] = gb_df['predicted_rate'] * female_ratio
    
    fig_gb = go.Figure()
    fig_gb.add_trace(go.Scatter(
        x=gb_df['time_idx'], y=gb_df['predicted_rate'],
        mode='lines+markers', name='Total Predicted',
        line=dict(color='#6366f1', width=3)
    ))
    fig_gb.add_trace(go.Scatter(
        x=gb_df['time_idx'], y=gb_df['male_forecast'],
        mode='lines+markers', name='Male (Estimated)',
        line=dict(color='#3ecf8e', width=2, dash='dot')
    ))
    fig_gb.add_trace(go.Scatter(
        x=gb_df['time_idx'], y=gb_df['female_forecast'],
        mode='lines+markers', name='Female (Estimated)',
        line=dict(color='#f59e0b', width=2, dash='dot')
    ))
    fig_gb.update_layout(
        **PLOTLY_BASE, height=350,
        xaxis=dict(gridcolor='#1e2d3d', zeroline=False, title='Time Index'),
        yaxis=dict(gridcolor='#1e2d3d', zeroline=False, title='Unemployment Rate (%)'),
        legend=dict(orientation='h', y=-0.2)
    )
    st.plotly_chart(fig_gb, width='stretch', config=CHART_CFG)

# ═════════════════════════════════════════════════════════════════════════════
# 📷  SMART SCANNER TAB
# ═════════════════════════════════════════════════════════════════════════════
with tab_scanner:

    st.markdown("""
    <div class='hero-title'>📷 Smart <span class='hl'>Scanner</span></div>
    <div class='hero-sub'>
      Face-based demographic detection → auto-fills your unemployment risk profile instantly.
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # ── Step 1: Camera Input ─────────────────────────────────────────────────
    st.markdown("<span class='label-sm'>📸 Step 1 — Capture Your Photo</span>", unsafe_allow_html=True)
    st.markdown("""
    <div class='card' style='margin-bottom:1rem;padding:1rem 1.4rem;'>
      <div style='font-size:0.82rem;color:#94a3b8;line-height:1.8;'>
        Allow camera access, frame your face clearly, then click <b>Take Photo</b>.
        DeepFace will detect your <b>age</b> and <b>gender</b> to auto-fill the prediction form.
      </div>
    </div>
    """, unsafe_allow_html=True)

    cam_col, preview_col = st.columns([1, 1])
    with cam_col:
        camera_image = st.camera_input("Take your photo", key="scanner_camera", label_visibility="collapsed")

    # ── Step 2: DeepFace Analysis ────────────────────────────────────────────
    detected_age    = None
    detected_gender = None
    gender_encoded_default = 0  # default Total

    if camera_image is not None:
        # Convert bytes → PIL → numpy
        # DeepFace/OpenCV expect BGR, PIL gives RGB → flip channels
        pil_img   = Image.open(camera_image).convert("RGB")
        img_rgb   = np.array(pil_img)          # H×W×3  RGB
        img_bgr   = img_rgb[:, :, ::-1].copy() # H×W×3  BGR  ← fix

        with preview_col:
            st.markdown("<span class='label-sm'>📷 Captured Photo</span>", unsafe_allow_html=True)
            st.image(pil_img, use_container_width=True)

        st.markdown("<span class='label-sm'>🧠 Step 2 — DeepFace Analysis</span>", unsafe_allow_html=True)

        with st.spinner("Analyzing face... please wait"):
            face_ok   = False
            _last_err = ""
            try:
                from deepface import DeepFace
                # Try progressively more lenient detector backends
                for _backend in ["opencv", "ssd", "skip"]:
                    try:
                        result = DeepFace.analyze(
                            img_path=img_bgr,
                            actions=['age', 'gender'],
                            enforce_detection=False,
                            detector_backend=_backend,
                            silent=True,
                        )
                        detected_age    = result[0]['age']
                        detected_gender = result[0]['dominant_gender']  # "Man" | "Woman"
                        st.session_state["_scanner_detected_age"] = int(detected_age)
                        face_ok = True
                        break  # success — stop trying
                    except Exception as _be:
                        _last_err = str(_be)
                        continue
            except Exception as e:
                _last_err = str(e)

            if not face_ok:
                st.markdown(f"""
                <div class='card card-crit' style='margin:0.5rem 0;'>
                  <div style='font-size:0.88rem;color:#f87171;'>
                    ⚠️ Could not detect face — please ensure your face is well-lit and centred.
                    <br/><span style='font-size:0.72rem;color:#64748b;'>Detail: {_last_err[:300]}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

        if face_ok and detected_age is not None:
            # Map gender label → encoded value
            gender_encoded_default = 1 if detected_gender == "Man" else 2

            # Display detection results
            d1, d2 = st.columns(2)
            with d1:
                st.markdown(f"""
                <div class='card' style='text-align:center;'>
                  <div style='font-size:0.6rem;letter-spacing:.15em;text-transform:uppercase;color:#64748b;'>Detected Age</div>
                  <div style='font-size:2.6rem;font-weight:800;color:#3ecf8e;font-family:JetBrains Mono,monospace;'>{int(detected_age)}</div>
                  <div style='font-size:0.72rem;color:#64748b;'>years old (estimated)</div>
                </div>
                """, unsafe_allow_html=True)
            with d2:
                gender_icon = "👨" if detected_gender == "Man" else "👩"
                gender_color = "#6366f1" if detected_gender == "Man" else "#f59e0b"
                st.markdown(f"""
                <div class='card' style='text-align:center;'>
                  <div style='font-size:0.6rem;letter-spacing:.15em;text-transform:uppercase;color:#64748b;'>Detected Gender</div>
                  <div style='font-size:2.6rem;font-weight:800;color:{gender_color};'>{gender_icon}</div>
                  <div style='font-size:1rem;font-weight:700;color:{gender_color};'>{detected_gender}</div>
                </div>
                """, unsafe_allow_html=True)

            st.divider()

            # ── Step 3: Auto-filled Prediction Form ─────────────────────────
            st.markdown("<span class='label-sm'>📝 Step 3 — Auto-filled Prediction Form</span>", unsafe_allow_html=True)
            st.markdown("""
            <div class='card' style='margin-bottom:1rem;padding:0.9rem 1.4rem;'>
              <div style='font-size:0.80rem;color:#94a3b8;'>
                Fields pre-filled from your face scan. Adjust any value then the prediction updates instantly.
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Derive education default from age
            if detected_age < 25:
                edu_default_idx = 1   # Higher Education (Recent Graduate)
                age_label = "🎓 Recent Graduate"
            elif detected_age <= 35:
                edu_default_idx = 1   # Higher Education (Experienced)
                age_label = "💼 Experienced Graduate"
            else:
                edu_default_idx = 0   # All Levels (Senior)
                age_label = "🏛️ Senior Professional"

            st.markdown(f"""
            <div style='display:inline-block;padding:4px 14px;border-radius:999px;
                        background:#0d1117;border:1px solid #3ecf8e;
                        color:#3ecf8e;font-size:0.8rem;font-weight:600;margin-bottom:1rem;'>
              {age_label} · Age {int(detected_age)}
            </div>
            """, unsafe_allow_html=True)

            f1, f2 = st.columns(2)
            f3, f4 = st.columns(2)

            with f1:
                st.markdown("<span class='label-sm'>👤 Gender (auto-detected)</span>", unsafe_allow_html=True)
                sc_gender_map  = {"Total": 0, "Male": 1, "Female": 2}
                sc_gender_rev  = {0: "Total", 1: "Male", 2: "Female"}
                sc_gender_sel  = st.selectbox(
                    "Gender", list(sc_gender_map.keys()),
                    index=gender_encoded_default,
                    key="sc_gender",
                    label_visibility="collapsed",
                )
                sc_gender_enc = sc_gender_map[sc_gender_sel]

            with f2:
                st.markdown("<span class='label-sm'>🎓 Education Level</span>", unsafe_allow_html=True)
                sc_edu_map = {"All Levels": 0, "Higher Education": 1}
                sc_edu_sel = st.selectbox(
                    "Education", list(sc_edu_map.keys()),
                    index=edu_default_idx,
                    key="sc_edu",
                    label_visibility="collapsed",
                )
                sc_edu_enc = sc_edu_map[sc_edu_sel]

            with f3:
                st.markdown("<span class='label-sm'>📍 Gouvernorat</span>", unsafe_allow_html=True)
                sc_gov = st.selectbox(
                    "Gouvernorat", GOUVERNORATS,
                    key="sc_gov",
                    label_visibility="collapsed",
                )

            with f4:
                st.markdown("<span class='label-sm'>📅 Year</span>", unsafe_allow_html=True)
                sc_year = st.slider("Year", 2007, 2026, 2025, key="sc_year", label_visibility="collapsed")

            st.markdown("<span class='label-sm'>📆 Quarter</span>", unsafe_allow_html=True)
            sc_qmap = {"Q1 (Jan–Mar)": 1, "Q2 (Apr–Jun)": 2, "Q3 (Jul–Sep)": 3, "Q4 (Oct–Dec)": 4}
            sc_qsel = st.selectbox("Quarter", list(sc_qmap.keys()), key="sc_quarter", label_visibility="collapsed")
            sc_qnum = sc_qmap[sc_qsel]

            st.divider()

            # ── Step 4: Run XGBoost Prediction ──────────────────────────────
            st.markdown("<span class='label-sm'>🎯 Step 4 — Prediction Results</span>", unsafe_allow_html=True)

            # Resolve gouvernorat index & chomscore
            sc_chomscore = get_chomscore(sc_gov)
            if le is not None:
                cl = le.classes_.tolist()
                sc_gov_enc = cl.index(sc_gov) if sc_gov in cl else 0
            else:
                sc_gov_enc = 0

            if MODEL_OK:
                sc_pred_val, sc_risk_class = predict(
                    sc_year, sc_qnum, sc_gender_enc, sc_edu_enc,
                    sc_gov_enc, sc_chomscore
                )

                sc_rc_color = RISK_COLOR[sc_risk_class]
                sc_rc_label = RISK_LABEL[sc_risk_class]
                sc_rc_badge = RISK_BADGE[sc_risk_class]

                r1, r2, r3 = st.columns(3)
                with r1:
                    st.markdown(f"""
                    <div class='card {CARD_CLASS[sc_risk_class]}' style='text-align:center;'>
                      <div style='font-size:0.6rem;letter-spacing:.15em;text-transform:uppercase;color:#64748b;'>
                        Predicted Unemployment Rate
                      </div>
                      <div style='font-size:2.8rem;font-weight:800;color:{sc_rc_color};
                                  font-family:JetBrains Mono,monospace;margin:6px 0;'>
                        {sc_pred_val:.1f}<span style='font-size:1.4rem;'>%</span>
                      </div>
                      <div style='font-size:0.72rem;color:#64748b;'>XGBoost Regressor output</div>
                    </div>
                    """, unsafe_allow_html=True)

                with r2:
                    risk_icons = {0: "🟢", 1: "🟡", 2: "🔴"}
                    st.markdown(f"""
                    <div class='card {CARD_CLASS[sc_risk_class]}' style='text-align:center;'>
                      <div style='font-size:0.6rem;letter-spacing:.15em;text-transform:uppercase;color:#64748b;'>
                        Risk Category
                      </div>
                      <div style='font-size:2.5rem;margin:6px 0;'>{risk_icons[sc_risk_class]}</div>
                      <div style='font-size:1.1rem;font-weight:700;color:{sc_rc_color};'>{sc_rc_label} Risk</div>
                      <div style='font-size:0.72rem;color:#64748b;margin-top:4px;'>XGBoost Classifier · class {sc_risk_class}/2</div>
                    </div>
                    """, unsafe_allow_html=True)

                with r3:
                    sc_nat_mean = float(cs_df[cs_df['gouvernorat'] != 'national']['chomscore'].mean())
                    sc_delta_cs = sc_chomscore - sc_nat_mean
                    delta_sign  = "+" if sc_delta_cs >= 0 else ""
                    st.markdown(f"""
                    <div class='card' style='text-align:center;'>
                      <div style='font-size:0.6rem;letter-spacing:.15em;text-transform:uppercase;color:#64748b;'>
                        ChomScore
                      </div>
                      <div style='font-size:2.8rem;font-weight:800;color:#6366f1;
                                  font-family:JetBrains Mono,monospace;margin:6px 0;'>
                        {sc_chomscore:.0f}<span style='font-size:1.2rem;'>/100</span>
                      </div>
                      <div style='font-size:0.72rem;color:#64748b;'>
                        {delta_sign}{sc_delta_cs:.1f} vs national avg ({sc_nat_mean:.1f})
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Fun message
                st.markdown(f"""
                <div class='card card-low' style='margin-top:1.2rem;text-align:center;padding:1.2rem 1.6rem;'>
                  <div style='font-size:1.05rem;font-weight:700;color:#3ecf8e;margin-bottom:.4rem;'>
                    🎯 Employability Profile Ready!
                  </div>
                  <div style='font-size:0.88rem;color:#94a3b8;line-height:1.8;'>
                    Based on your <b>face scan</b> + <b>{sc_gov}</b>, the model predicts a
                    <b style='color:{sc_rc_color};'>{sc_pred_val:.1f}% unemployment rate</b>
                    with a <b style='color:{sc_rc_color};'>{sc_rc_label} Risk</b> profile.<br/>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                def apply_scanner_profile():
                    st.session_state["global_gov"] = st.session_state["sc_gov"]
                    st.session_state["global_gender"] = st.session_state["sc_gender"]
                    st.session_state["global_edu"] = st.session_state["sc_edu"]
                    st.session_state["global_year"] = st.session_state["sc_year"]
                    st.session_state["global_quarter"] = st.session_state["sc_quarter"]
                    st.session_state["_show_success_msg"] = True

                st.button("✨ Apply Profile to Entire App", on_click=apply_scanner_profile, use_container_width=True, type="primary")
                
                if st.session_state.get("_show_success_msg", False):
                    st.success("App updated! The sidebar and Chatbot now use your scanned profile.")
                    st.session_state["_show_success_msg"] = False

            else:
                st.warning("⚠️ XGBoost models not loaded — prediction unavailable.")

    else:
        # Placeholder when no photo taken yet
        st.markdown("""
        <div style='text-align:center;padding:3rem 1rem;'>
          <div style='font-size:3.5rem;margin-bottom:1rem;'>📷</div>
          <div style='font-size:1.1rem;font-weight:600;color:#e2e8f0;margin-bottom:0.4rem;'>
            No photo captured yet
          </div>
          <div style='font-size:0.82rem;color:#64748b;'>
            Use the camera above to take your photo and get an instant AI-powered unemployment risk prediction.
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# 🤖  AI ADVISOR TAB — TunisChomBot (Groq / LLaMA-3.3)
# ═════════════════════════════════════════════════════════════════════════════
with tab_chat:

    st.markdown("""
    <div class='hero-title'>🤖 <span class='hl'>TunisChomBot</span></div>
    <div class='hero-sub'>
      AI career advisor powered by LLaMA-3.3 · Context-aware · Free via Groq API
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # ── Groq API key input ───────────────────────────────────────────────────
    with st.expander("🔑 Configure Groq API Key", expanded="groq_key" not in st.session_state):
        st.markdown("""
        <div style='font-size:0.82rem;color:#94a3b8;line-height:1.8;margin-bottom:.5rem;'>
          Get your <b>free</b> API key at
          <a href='https://console.groq.com/keys' target='_blank'
             style='color:#3ecf8e;'>console.groq.com/keys</a>
          — no credit card required. Paste it below to activate the chatbot.
        </div>
        """, unsafe_allow_html=True)
        key_input = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            value=st.session_state.get("groq_key", ""),
            key="groq_key_input",
            label_visibility="collapsed",
        )
        if st.button("✅ Save Key", key="save_groq_key"):
            if key_input.strip().startswith("gsk_"):
                st.session_state["groq_key"] = key_input.strip()
                st.success("API key saved! You can now chat with TunisChomBot.")
                st.rerun()
            else:
                st.error("Invalid key — Groq keys start with `gsk_`.")

    groq_ready = "groq_key" in st.session_state and st.session_state["groq_key"]

    if not groq_ready:
        st.markdown("""
        <div style='text-align:center;padding:3rem 1rem;'>
          <div style='font-size:3rem;margin-bottom:1rem;'>🔑</div>
          <div style='font-size:1rem;font-weight:600;color:#e2e8f0;margin-bottom:.4rem;'>
            Enter your Groq API key above to start chatting
          </div>
          <div style='font-size:0.80rem;color:#64748b;'>
            Free key · No credit card · 14,400 requests/day on LLaMA-3.3-70B
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Build dynamic system prompt from sidebar state ───────────────────
        _scanner_age_ctx = st.session_state.get("_scanner_detected_age", None)
        _age_ctx_str = (
            f"{int(_scanner_age_ctx)} (detected via face scan)"
            if _scanner_age_ctx else "unknown (no scan performed)"
        )
        _nat_avg = float(cs_df[cs_df["gouvernorat"] != "national"]["chomscore"].mean())

        _system_prompt = f"""You are TunisChomBot, an expert AI career advisor specialized in the Tunisian graduate job market.

You have real-time access to this user's employment profile from the dashboard:
- Gouvernorat: {gouvernorat}
- Gender: {gender_sel}
- Education: {edu_sel}
- Year/Quarter analyzed: {year} Q{quarter_num}
- Predicted unemployment rate: {pred_value:.1f}%
- Risk category: {RISK_LABEL[risk_class]} (class {risk_class}/2)
- ChomScore: {gov_chomscore:.1f}/100  (national avg ~{_nat_avg:.1f})
- Age detected by face scan: {_age_ctx_str}
- National baseline unemployment: 16.5%

Instructions:
- Give personalized, actionable career advice grounded in the profile above.
- Always reference the user's specific gouvernorat, ChomScore, and risk level.
- Compare regions when relevant (mention actual ChomScores if you know them).
- Focus ONLY on: employment, career paths, skill-building, Tunisian job market, relocation, certifications, entrepreneurship, and study options.
- Politely redirect off-topic questions back to career topics.
- Be concise (3-5 sentences or bullet points), always encouraging and solution-oriented.
- Reply in the same language the user writes in (French or English)."""

        # ── Initialize chat history ──────────────────────────────────────────
        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = []

        col_chat, col_ctx = st.columns([2.2, 1])

        # ── Context card (right column) ──────────────────────────────────────
        with col_ctx:
            _rc_c = RISK_COLOR[risk_class]
            st.markdown(f"""
            <div class='card' style='position:sticky;top:1rem;'>
              <div style='font-size:0.6rem;letter-spacing:.15em;text-transform:uppercase;
                          color:#64748b;margin-bottom:.8rem;'>📊 Bot Context (Live)</div>

              <div style='font-size:0.72rem;color:#94a3b8;margin-bottom:.2rem;'>📍 Gouvernorat</div>
              <div style='font-size:0.92rem;font-weight:700;color:#e2e8f0;
                          margin-bottom:.7rem;'>{gouvernorat}</div>

              <div style='font-size:0.72rem;color:#94a3b8;margin-bottom:.2rem;'>📉 Predicted Rate</div>
              <div style='font-size:1.5rem;font-weight:800;color:{_rc_c};
                          font-family:JetBrains Mono,monospace;margin-bottom:.7rem;'>{pred_value:.1f}%</div>

              <div style='font-size:0.72rem;color:#94a3b8;margin-bottom:.2rem;'>🎯 Risk Level</div>
              <div style='font-size:0.92rem;font-weight:700;color:{_rc_c};
                          margin-bottom:.7rem;'>{RISK_LABEL[risk_class]} Risk</div>

              <div style='font-size:0.72rem;color:#94a3b8;margin-bottom:.2rem;'>📈 ChomScore</div>
              <div style='font-size:1.2rem;font-weight:700;color:#6366f1;
                          font-family:JetBrains Mono,monospace;margin-bottom:.7rem;'>{gov_chomscore:.0f}/100</div>

              <div style='font-size:0.72rem;color:#94a3b8;margin-bottom:.2rem;'>👤 Profile</div>
              <div style='font-size:0.82rem;color:#e2e8f0;'>{gender_sel} · {edu_sel}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown("<span class='label-sm'>💡 Quick Questions</span>", unsafe_allow_html=True)

            _suggestions = [
                f"What jobs are available in {gouvernorat}?",
                "What skills should I learn?",
                "Should I move to Tunis?",
                "How can I reduce my unemployment risk?",
                "Best certifications for Tunisia?",
                "Tell me about freelancing opportunities",
            ]
            for _sug in _suggestions:
                if st.button(_sug, key=f"sug_{hash(_sug)}", use_container_width=True):
                    st.session_state["chat_messages"].append({"role": "user", "content": _sug})
                    st.session_state["_pending_reply"] = _sug
                    st.rerun()

            if st.button("🗑️ Clear Chat", key="clear_chat_btn", use_container_width=True):
                st.session_state["chat_messages"] = []
                st.session_state.pop("_pending_reply", None)
                st.rerun()

        # ── Chat area (left column) ──────────────────────────────────────────
        with col_chat:

            # Welcome banner (shown only when history is empty)
            if not st.session_state["chat_messages"]:
                st.markdown(f"""
                <div class='card card-low' style='margin-bottom:1.2rem;'>
                  <div style='font-size:0.95rem;font-weight:700;color:#3ecf8e;margin-bottom:.5rem;'>
                    👋 Hello! I'm TunisChomBot
                  </div>
                  <div style='font-size:0.84rem;color:#94a3b8;line-height:1.9;'>
                    I've loaded your profile automatically:<br/>
                    📍 <b style='color:#e2e8f0;'>{gouvernorat}</b> ·
                    📉 <b style='color:{RISK_COLOR[risk_class]};'>{pred_value:.1f}% unemployment risk</b> ·
                    🎯 <b style='color:{RISK_COLOR[risk_class]};'>{RISK_LABEL[risk_class]} Risk</b><br/><br/>
                    Ask me anything about your career, regional opportunities, skills to learn,
                    or whether to relocate. Use the quick questions on the right to get started →
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # Render existing messages
            for _msg in st.session_state["chat_messages"]:
                with st.chat_message(_msg["role"],
                                     avatar="👤" if _msg["role"] == "user" else "🤖"):
                    st.markdown(_msg["content"])

            # Helper: call Groq and stream the reply
            def _ask_groq(user_text: str) -> str:
                try:
                    from groq import Groq
                    _client = Groq(api_key=st.session_state["groq_key"])
                    _payload = [{"role": "system", "content": _system_prompt}]
                    _payload += [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["chat_messages"]
                    ]
                    _r = _client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=_payload,
                        temperature=0.72,
                        max_tokens=900,
                    )
                    return _r.choices[0].message.content
                except Exception as _exc:
                    return f"⚠️ Error: {str(_exc)[:250]}. Please verify your Groq API key."

            # Handle pending reply from suggestion buttons
            if "_pending_reply" in st.session_state:
                _pending = st.session_state.pop("_pending_reply")
                with st.chat_message("assistant", avatar="🤖"):
                    with st.spinner("TunisChomBot is thinking..."):
                        _bot_reply = _ask_groq(_pending)
                    st.markdown(_bot_reply)
                st.session_state["chat_messages"].append({"role": "assistant", "content": _bot_reply})

            # Chat input box
            _user_input = st.chat_input(
                f"Ask TunisChomBot about careers in {gouvernorat}...",
                key="chatbot_main_input",
            )
            if _user_input:
                st.session_state["chat_messages"].append({"role": "user", "content": _user_input})
                with st.chat_message("user", avatar="👤"):
                    st.markdown(_user_input)
                with st.chat_message("assistant", avatar="🤖"):
                    with st.spinner("TunisChomBot is thinking..."):
                        _bot_reply = _ask_groq(_user_input)
                    st.markdown(_bot_reply)
                st.session_state["chat_messages"].append({"role": "assistant", "content": _bot_reply})
