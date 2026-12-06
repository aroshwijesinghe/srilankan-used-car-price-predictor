"""
Sri Lanka Used Car Price Predictor — Streamlit application.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = Path(__file__).resolve().parent / "assets"

# Bump this when forcing Streamlit Cloud to pick up UI changes.
APP_UI_VERSION = "2026-03-22-ui3"

from predict import predict_price  # noqa: E402

BRAND_MODELS = {
    "Toyota": ["Aqua", "Prius", "Corolla", "Vitz", "Axio", "Premio", "CHR", "Raize", "Hilux", "Land Cruiser Prado"],
    "Honda": ["Fit", "Vezel", "Civic", "Grace", "CR-V", "City"],
    "Suzuki": ["Alto", "Wagon R", "Swift", "Spacia", "Hustler", "Every"],
    "Nissan": ["Leaf", "Note", "March", "X-Trail", "Sunny"],
    "Mitsubishi": ["Montero", "Outlander", "Xpander", "Lancer", "Attrage"],
    "Micro": ["Panda", "Trend", "VXI"],
    "Hyundai": ["Elantra", "Tucson", "i10", "Kona"],
    "BMW": ["320i", "X1", "520d"],
    "Mercedes-Benz": ["C200", "E300", "A180"],
    "MG": ["ZS", "HS", "ZSEV"],
}

DISTRICTS = [
    "Colombo",
    "Gampaha",
    "Kalutara",
    "Kandy",
    "Galle",
    "Kurunegala",
    "Matara",
    "Negombo",
    "Ratnapura",
    "Anuradhapura",
    "Jaffna",
    "Badulla",
    "Nuwara Eliya",
    "Hambantota",
    "Batticaloa",
]

DEFAULT_ENGINE = {
    ("Toyota", "Aqua"): 1500,
    ("Toyota", "Prius"): 1800,
    ("Toyota", "Hilux"): 2800,
    ("Suzuki", "Alto"): 800,
    ("Suzuki", "Wagon R"): 660,
    ("Nissan", "Leaf"): 0,
    ("Hyundai", "Kona"): 0,
    ("MG", "ZSEV"): 0,
    ("Micro", "Panda"): 1000,
}

ELECTRIC_MODELS = {("Nissan", "Leaf"), ("Hyundai", "Kona"), ("MG", "ZSEV")}
HYBRID_MODELS = {("Toyota", "Aqua"), ("Toyota", "Prius"), ("Honda", "Fit"), ("Honda", "Vezel")}

QUICK_EXAMPLES = [
    {
        "label": "Toyota Aqua · Colombo",
        "brand": "Toyota",
        "model": "Aqua",
        "year": 2015,
        "mileage": 63000,
        "engine_cc": 1500,
        "fuel": "Hybrid",
        "transmission": "Automatic",
        "condition": "Used",
        "district": "Colombo",
    },
    {
        "label": "Suzuki Alto · Gampaha",
        "brand": "Suzuki",
        "model": "Alto",
        "year": 2018,
        "mileage": 42000,
        "engine_cc": 800,
        "fuel": "Petrol",
        "transmission": "Automatic",
        "condition": "Used",
        "district": "Gampaha",
    },
    {
        "label": "Nissan Leaf · Kandy",
        "brand": "Nissan",
        "model": "Leaf",
        "year": 2019,
        "mileage": 38000,
        "engine_cc": 0,
        "fuel": "Electric",
        "transmission": "Automatic",
        "condition": "Used",
        "district": "Kandy",
    },
]

FIGURE_SPECS = [
    ("01_rmse_comparison.png", "RMSE comparison", "Lower bars are better. Orange highlights the selected model."),
    ("02_metrics_heatmap.png", "Metrics heatmap", "Relative scores across models — greener is better."),
    ("03_pred_vs_actual.png", "Predicted vs actual", "Points near the red diagonal are accurate predictions."),
    ("04_residuals.png", "Residuals", "Centred near zero means little systematic price bias."),
    ("05_baseline_vs_selected.png", "Baseline vs selected", "Direct gap between linear baseline and the ensemble."),
    ("06_brand_distribution.png", "Brand distribution", "How brands appear in the curated Sri Lankan listings."),
    ("07_price_distribution.png", "Price distribution", "Spread of listing prices used for training and evaluation."),
]


def format_lkr(value: int | float) -> str:
    return f"Rs. {value:,.0f}"


def format_metric_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if "LKR" in col:
            out[col] = out[col].map(lambda x: f"{x:,.0f}")
        elif col == "R2":
            out[col] = out[col].map(lambda x: f"{x:.4f}")
        elif "%" in col:
            out[col] = out[col].map(lambda x: f"{x:.2f}")
    return out


def default_fuel(brand: str, model: str) -> str:
    if (brand, model) in ELECTRIC_MODELS:
        return "Electric"
    if (brand, model) in HYBRID_MODELS:
        return "Hybrid"
    if model in {"Hilux", "Montero", "520d"}:
        return "Diesel"
    return "Petrol"


@st.cache_resource
def load_metrics():
    path = ROOT / "reports" / "metrics.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def bg_data_uri() -> str | None:
    path = ASSETS / "app_bg_car.jpg"
    if not path.exists():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def inject_styles() -> None:
    bg = bg_data_uri()
    bg_rule = (
        f'background-image: linear-gradient(145deg, rgba(12, 18, 28, 0.78), rgba(18, 28, 40, 0.62)), url("{bg}");'
        if bg
        else "background: linear-gradient(145deg, #0c121c, #1a2838);"
    )
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

html, body, [class*="css"] {{
  font-family: 'DM Sans', sans-serif;
}}

.stApp {{
  {bg_rule}
  background-size: cover;
  background-position: center center;
  background-attachment: fixed;
  background-repeat: no-repeat;
}}

[data-testid="stHeader"] {{
  background: rgba(10, 16, 24, 0.45);
  backdrop-filter: blur(10px);
}}

[data-testid="stToolbar"] {{
  right: 1rem;
}}

/* Hide Streamlit Deploy button only */
.stDeployButton,
.stAppDeployButton,
[data-testid="stAppDeployButton"],
div[data-testid="stToolbar"] [data-testid="stAppDeployButton"] {{
  display: none !important;
  visibility: hidden !important;
  width: 0 !important;
  height: 0 !important;
  padding: 0 !important;
  margin: 0 !important;
  overflow: hidden !important;
}}

.block-container {{
  padding-top: 1.4rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1180px;
}}

h1, h2, h3, .hero-title {{
  font-family: 'Fraunces', Georgia, serif !important;
  letter-spacing: -0.02em;
  color: #f7f3ea !important;
}}

.stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p {{
  color: #e8eef7 !important;
}}

[data-testid="stCaption"] {{
  color: #c5d0df !important;
}}

.hero-shell {{
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 22px;
  padding: 1.25rem 1.4rem 1.1rem;
  margin-bottom: 1rem;
  backdrop-filter: blur(14px);
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.22);
}}

.hero-kicker {{
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #f0c27a !important;
  margin-bottom: 0.35rem;
}}

.hero-title {{
  font-size: 2.05rem !important;
  margin: 0 0 0.35rem 0 !important;
  line-height: 1.15;
}}

.hero-sub {{
  color: #d7e0ec !important;
  font-size: 1rem;
  margin: 0;
  max-width: 52rem;
}}

.step-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  margin: 0.95rem 0 0.2rem;
}}

.step-chip {{
  background: rgba(240, 194, 122, 0.14);
  border: 1px solid rgba(240, 194, 122, 0.35);
  color: #ffe7bf !important;
  border-radius: 999px;
  padding: 0.32rem 0.75rem;
  font-size: 0.82rem;
  font-weight: 600;
}}

.panel {{
  background: rgba(255, 255, 255, 0.09);
  border: 1px solid rgba(255, 255, 255, 0.15);
  border-radius: 20px;
  padding: 1.05rem 1.15rem 1.15rem;
  backdrop-filter: blur(16px);
  box-shadow: 0 14px 34px rgba(0, 0, 0, 0.18);
  margin-bottom: 0.85rem;
}}

.panel-title {{
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.25rem;
  color: #fff8ee !important;
  margin: 0 0 0.2rem 0;
}}

.panel-hint {{
  color: #c9d5e4 !important;
  font-size: 0.9rem;
  margin-bottom: 0.75rem;
}}

.price-card {{
  background: linear-gradient(160deg, rgba(240, 194, 122, 0.22), rgba(255, 255, 255, 0.08));
  border: 1px solid rgba(240, 194, 122, 0.42);
  border-radius: 18px;
  padding: 1.1rem 1.15rem;
  text-align: center;
  margin: 0.4rem 0 0.9rem;
}}

.price-label {{
  font-size: 0.84rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #f6d7a4 !important;
  font-weight: 700;
  margin-bottom: 0.35rem;
}}

.price-value {{
  font-family: 'Fraunces', Georgia, serif;
  font-size: 2.35rem;
  font-weight: 700;
  color: #fffaf1 !important;
  line-height: 1.1;
}}

.price-meta {{
  margin-top: 0.45rem;
  color: #e4ecf7 !important;
  font-size: 0.95rem;
}}

.band-box {{
  background: rgba(255, 255, 255, 0.08);
  border-radius: 14px;
  padding: 0.75rem 0.9rem;
  border: 1px solid rgba(255, 255, 255, 0.12);
  margin-bottom: 0.75rem;
}}

.band-title {{
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #cfd9e7 !important;
  margin-bottom: 0.2rem;
}}

.band-value {{
  font-weight: 700;
  color: #fff !important;
  font-size: 1.02rem;
}}

.empty-result {{
  text-align: center;
  padding: 1.4rem 0.8rem 0.6rem;
}}

.anim-stage {{
  width: 88px;
  height: 64px;
  margin: 0.15rem auto 0.85rem;
  position: relative;
  overflow: hidden;
}}

.anim-road {{
  position: absolute;
  left: 0;
  right: 0;
  bottom: 10px;
  height: 2px;
  background: linear-gradient(90deg, transparent, rgba(240, 194, 122, 0.55), transparent);
}}

.anim-road::before,
.anim-road::after {{
  content: "";
  position: absolute;
  top: 0;
  width: 18px;
  height: 2px;
  background: rgba(255, 248, 238, 0.45);
  animation: road-dash 1.35s linear infinite;
}}

.anim-road::before {{ left: -20px; }}
.anim-road::after {{ left: 30px; animation-delay: 0.45s; }}

.anim-car {{
  width: 54px;
  height: 28px;
  margin: 12px auto 0;
  position: relative;
  animation: car-bob 1.8s ease-in-out infinite;
}}

.anim-car svg {{
  width: 100%;
  height: 100%;
  display: block;
  filter: drop-shadow(0 4px 10px rgba(232, 180, 95, 0.28));
}}

.anim-pulse-ring {{
  position: absolute;
  left: 50%;
  top: 42%;
  width: 70px;
  height: 70px;
  margin: -35px 0 0 -35px;
  border-radius: 50%;
  border: 1px solid rgba(240, 194, 122, 0.28);
  animation: pulse-ring 2.2s ease-out infinite;
  pointer-events: none;
}}

.price-ready-anim {{
  width: 42px;
  height: 42px;
  margin: 0 auto 0.65rem;
  border-radius: 50%;
  border: 2px solid rgba(240, 194, 122, 0.55);
  display: flex;
  align-items: center;
  justify-content: center;
  animation: ready-pop 0.55s ease-out;
  background: rgba(240, 194, 122, 0.12);
}}

.price-ready-anim svg {{
  width: 20px;
  height: 20px;
}}

@keyframes car-bob {{
  0%, 100% {{ transform: translateY(0); }}
  50% {{ transform: translateY(-4px); }}
}}

@keyframes road-dash {{
  from {{ transform: translateX(0); opacity: 0.2; }}
  20% {{ opacity: 0.8; }}
  to {{ transform: translateX(110px); opacity: 0.15; }}
}}

@keyframes pulse-ring {{
  0% {{ transform: scale(0.55); opacity: 0.55; }}
  100% {{ transform: scale(1.15); opacity: 0; }}
}}

@keyframes ready-pop {{
  0% {{ transform: scale(0.7); opacity: 0; }}
  70% {{ transform: scale(1.08); opacity: 1; }}
  100% {{ transform: scale(1); opacity: 1; }}
}}

div[data-testid="stMetric"] {{
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 14px;
  padding: 0.65rem 0.8rem;
}}

div[data-testid="stMetric"] label {{
  color: #c9d5e4 !important;
}}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
  color: #fff8ee !important;
  font-size: 1.15rem;
}}

/* Number inputs — override Streamlit red/green status shells */
div[data-testid="stNumberInputContainer"],
div[data-testid="stNumberInput"] div[data-baseweb="input"],
.stNumberInput [data-testid="stNumberInputContainer"] {{
  background: rgba(18, 26, 38, 0.92) !important;
  border: 1px solid rgba(240, 194, 122, 0.35) !important;
  border-radius: 12px !important;
  box-shadow: none !important;
  color: #f7f3ea !important;
}}

.stNumberInput input,
input[data-testid="stNumberInputField"] {{
  background: transparent !important;
  color: #fff8ee !important;
  caret-color: #f0c27a !important;
  font-weight: 600 !important;
  font-size: 1rem !important;
  -webkit-text-fill-color: #fff8ee !important;
}}

.stNumberInput input::placeholder {{
  color: rgba(232, 238, 247, 0.45) !important;
  -webkit-text-fill-color: rgba(232, 238, 247, 0.45) !important;
}}

button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {{
  background: rgba(240, 194, 122, 0.18) !important;
  color: #ffe7bf !important;
  border-left: 1px solid rgba(240, 194, 122, 0.28) !important;
  border-radius: 0 !important;
}}

button[data-testid="stNumberInputStepDown"]:hover,
button[data-testid="stNumberInputStepUp"]:hover {{
  background: rgba(240, 194, 122, 0.32) !important;
  color: #fff8ee !important;
}}

button[data-testid="stNumberInputStepDown"] svg,
button[data-testid="stNumberInputStepUp"] svg {{
  fill: #ffe7bf !important;
  color: #ffe7bf !important;
}}

.stTextInput input {{
  background: rgba(18, 26, 38, 0.92) !important;
  color: #fff8ee !important;
  border-radius: 12px !important;
  border: 1px solid rgba(240, 194, 122, 0.35) !important;
  -webkit-text-fill-color: #fff8ee !important;
}}

.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {{
  background: rgba(18, 26, 38, 0.92) !important;
  color: #f5f8fc !important;
  border-radius: 12px !important;
  border-color: rgba(240, 194, 122, 0.35) !important;
}}

.stSlider [data-baseweb="slider"] div {{
  color: #f5f8fc !important;
}}

.stSlider [data-testid="stThumbValue"] {{
  color: #ffe7bf !important;
  background: rgba(18, 26, 38, 0.92) !important;
  border: 1px solid rgba(240, 194, 122, 0.45) !important;
  border-radius: 8px !important;
  padding: 0.15rem 0.4rem !important;
}}

.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] {{
  color: #c9d5e4 !important;
}}

div[data-testid="stSlider"] [role="slider"] {{
  background-color: #e8b45f !important;
  box-shadow: 0 0 0 3px rgba(232, 180, 95, 0.28) !important;
}}

/* Expander headers — readable on glass panels */
div[data-testid="stExpander"] {{
  background: rgba(14, 22, 34, 0.72) !important;
  border: 1px solid rgba(240, 194, 122, 0.22) !important;
  border-radius: 14px !important;
  overflow: hidden;
}}

div[data-testid="stExpander"] details summary,
div[data-testid="stExpander"] details summary span,
div[data-testid="stExpander"] details summary p {{
  color: #fff8ee !important;
  font-weight: 600 !important;
}}

div[data-testid="stExpander"] details summary {{
  background: rgba(240, 194, 122, 0.12) !important;
}}

div[data-testid="stExpander"] details summary:hover {{
  background: rgba(240, 194, 122, 0.2) !important;
}}

.stButton > button {{
  border-radius: 12px !important;
  font-weight: 700 !important;
  transition: transform 0.12s ease, box-shadow 0.12s ease !important;
}}

.stButton > button:hover {{
  transform: translateY(-1px);
  box-shadow: 0 8px 18px rgba(0, 0, 0, 0.22);
}}

.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, #e8b45f, #c9842f) !important;
  color: #1a1208 !important;
  border: none !important;
}}

.stButton > button[kind="secondary"] {{
  background: rgba(255, 255, 255, 0.12) !important;
  color: #fff !important;
  border: 1px solid rgba(255, 255, 255, 0.25) !important;
}}

/* Insights tabs — high contrast on dark car background */
div[data-testid="stTabs"] {{
  background: rgba(12, 18, 28, 0.82) !important;
  border: 1px solid rgba(240, 194, 122, 0.28) !important;
  border-radius: 14px !important;
  padding: 0.45rem 0.55rem 0.65rem !important;
  backdrop-filter: blur(12px);
}}

div[data-testid="stTabs"] [role="tablist"] {{
  gap: 0.2rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.14) !important;
}}

html body div[data-testid="stTab"],
html body div[data-testid="stTabs"] [role="tab"],
html body div[data-testid="stTab"] * {{
  color: #f3f6fb !important;
  -webkit-text-fill-color: #f3f6fb !important;
  fill: #f3f6fb !important;
}}

html body div[data-testid="stTab"],
html body div[data-testid="stTabs"] [role="tab"] {{
  background: transparent !important;
  font-weight: 600 !important;
  opacity: 1 !important;
  border-radius: 8px 8px 0 0 !important;
}}

html body div[data-testid="stTab"] p,
html body div[data-testid="stTab"] span,
html body div[data-testid="stTabs"] [role="tab"] p,
html body div[data-testid="stTabs"] [data-testid="stMarkdownContainer"] p {{
  color: #f3f6fb !important;
  -webkit-text-fill-color: #f3f6fb !important;
  opacity: 1 !important;
}}

html body div[data-testid="stTab"][aria-selected="true"],
html body div[data-testid="stTab"][data-selected="true"] {{
  background: rgba(240, 194, 122, 0.18) !important;
}}

html body div[data-testid="stTab"][aria-selected="true"] p,
html body div[data-testid="stTab"][data-selected="true"] p,
html body div[data-testid="stTab"][aria-selected="true"] span,
html body div[data-testid="stTab"][data-selected="true"] span {{
  color: #ffe7bf !important;
  -webkit-text-fill-color: #ffe7bf !important;
  font-weight: 700 !important;
}}

div[data-testid="stTab"]:hover,
div[data-testid="stTabs"] [role="tab"]:hover {{
  color: #fff8ee !important;
  background: rgba(240, 194, 122, 0.1) !important;
}}

div[data-testid="stTab"] .react-aria-SelectionIndicator,
div[data-testid="stTabs"] .react-aria-SelectionIndicator {{
  background: #e8b45f !important;
  height: 3px !important;
}}

div[data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  background-color: #e8b45f !important;
  height: 3px !important;
}}

.stAlert {{
  border-radius: 12px !important;
}}

[data-testid="stDataFrame"] {{
  background: rgba(255, 255, 255, 0.06);
  border-radius: 12px;
}}

section.main > div {{
  color: #eef3f9;
}}
</style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    defaults = {
        "page": "predict",
        "last_result": None,
        "last_payload": None,
        "brand": "Toyota",
        "model": "Aqua",
        "year": 2015,
        "mileage": 63000,
        "engine_cc": 1500,
        "fuel": "Hybrid",
        "transmission": "Automatic",
        "condition": "Used",
        "district": "Colombo",
        "ac": "Available",
        "ps": "Available",
        "pm": "Available",
        "pw": "Available",
        "_sync_car": ("Toyota", "Aqua"),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to_insights() -> None:
    st.session_state.page = "insights"


def go_to_predict() -> None:
    st.session_state.page = "predict"


def apply_example(example: dict) -> None:
    st.session_state.brand = example["brand"]
    st.session_state.model = example["model"]
    st.session_state.year = example["year"]
    st.session_state.mileage = example["mileage"]
    st.session_state.engine_cc = example["engine_cc"]
    st.session_state.fuel = example["fuel"]
    st.session_state.transmission = example["transmission"]
    st.session_state.condition = example["condition"]
    st.session_state.district = example["district"]
    st.session_state._sync_car = (example["brand"], example["model"])
    st.session_state.ac = "Available"
    st.session_state.ps = "Available"
    st.session_state.pm = "Available"
    st.session_state.pw = "Available"


def sync_car_defaults(brand: str, model: str) -> None:
    current = (brand, model)
    if st.session_state.get("_sync_car") != current:
        st.session_state.engine_cc = DEFAULT_ENGINE.get(current, 1500)
        st.session_state.fuel = default_fuel(brand, model)
        st.session_state._sync_car = current


def render_hero(title: str, subtitle: str, show_steps: bool = False) -> None:
    steps = ""
    if show_steps:
        steps = """
        <div class="step-row">
          <span class="step-chip">1 · Pick the car</span>
          <span class="step-chip">2 · Set specs</span>
          <span class="step-chip">3 · Predict fair price</span>
          <span class="step-chip">4 · View ML insights</span>
        </div>
        """
    st.markdown(
        f"""
        <div class="hero-shell">
          <div class="hero-kicker">Sri Lanka · Used cars · LKR · UI {APP_UI_VERSION}</div>
          <h1 class="hero-title">{title}</h1>
          <p class="hero-sub">{subtitle}</p>
          {steps}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header_metrics(metrics: dict | None) -> None:
    if not metrics:
        return
    c1, c2, c3, c4 = st.columns(4)
    best = metrics["test_metrics"][metrics["best_model"]]
    c1.metric("Selected model", metrics["best_model"].replace("_", " ").title())
    c2.metric("Test R²", f"{best['r2']:.3f}")
    c3.metric("Test MAE", format_lkr(int(best["mae_lkr"])))
    c4.metric(
        "RMSE vs Linear",
        f"-{metrics['baseline_comparison']['rmse_improvement_vs_linear_pct']}%",
    )


def render_prediction_panel(metrics: dict | None) -> None:
    st.markdown(
        """
        <div class="panel">
          <div class="panel-title">Your estimate</div>
          <div class="panel-hint">Updates instantly after you click Predict price.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    result = st.session_state.last_result
    payload = st.session_state.last_payload

    if result is None or payload is None:
        st.markdown(
            """
            <div class="panel empty-result">
              <div class="anim-stage" aria-hidden="true">
                <div class="anim-pulse-ring"></div>
                <div class="anim-car">
                  <svg viewBox="0 0 64 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M8 22h48l-4-11a6 6 0 0 0-5.6-3.8H17.6A6 6 0 0 0 12 11L8 22Z" fill="#e8b45f"/>
                    <path d="M16 11.2 19.5 5h25L48 11.2" stroke="#ffe7bf" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                    <circle cx="18" cy="23.5" r="3.4" fill="#0c121c" stroke="#f3f6fb" stroke-width="1.8"/>
                    <circle cx="46" cy="23.5" r="3.4" fill="#0c121c" stroke="#f3f6fb" stroke-width="1.8"/>
                    <path d="M25 8.5h14" stroke="#162032" stroke-width="1.8" stroke-linecap="round"/>
                  </svg>
                </div>
                <div class="anim-road"></div>
              </div>
              <p><strong>No prediction yet</strong></p>
              <p>Fill vehicle details on the left — or tap a quick example — then press
              <strong>Predict price</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sample_path = ROOT / "data" / "processed" / "cleaned_listings.csv"
        if sample_path.exists():
            with st.expander("Browse sample listings", expanded=False):
                sample = pd.read_csv(sample_path).sample(5, random_state=7)[
                    ["brand", "model", "year_of_manufacture", "district", "price_lkr"]
                ]
                sample["price_lkr"] = sample["price_lkr"].map(lambda x: f"Rs. {x:,.0f}")
                st.dataframe(sample, use_container_width=True, hide_index=True)
        return

    age = 2025 - int(payload["year_of_manufacture"])
    st.markdown(
        f"""
        <div class="price-card">
          <div class="price-ready-anim" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M5 12.5 9.5 17 19 7.5" stroke="#ffe7bf" stroke-width="2.4"
                stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
          <div class="price-label">Estimated fair listing price</div>
          <div class="price-value">{format_lkr(result["predicted_price_lkr"])}</div>
          <div class="price-meta">
            ≈ <strong>{result["predicted_price_lakhs"]} lakhs</strong>
            · {payload["brand"]} {payload["model"]} · {payload["year_of_manufacture"]}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        f"{payload['condition']} · {payload['district']} · "
        f"{int(payload['mileage_km']):,} km · {age} year(s) old · "
        f"{payload['fuel_type']} / {payload['transmission']}"
    )

    if metrics:
        mae = metrics["test_metrics"][metrics["best_model"]]["mae_lkr"]
        low = max(100000, result["predicted_price_lkr"] - mae)
        high = result["predicted_price_lkr"] + mae
        st.markdown(
            f"""
            <div class="band-box">
              <div class="band-title">Approx. uncertainty band (± test MAE)</div>
              <div class="band-value">{format_lkr(int(low))} — {format_lkr(int(high))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(f"Model used: `{result['model_name']}`")
    st.button(
        "View more — ML evaluation & insights",
        type="secondary",
        use_container_width=True,
        on_click=go_to_insights,
        key="view_more_btn",
    )


def render_predict_page(metrics: dict | None) -> None:
    render_hero(
        "Used Car Price Predictor",
        "Estimate a fair Sri Lankan listing price in a few taps — then open the full "
        "evaluation matrices, charts, and modelling story.",
        show_steps=True,
    )
    render_header_metrics(metrics)

    st.markdown("##### Quick examples")
    ex_cols = st.columns(len(QUICK_EXAMPLES))
    for col, example in zip(ex_cols, QUICK_EXAMPLES):
        with col:
            st.button(
                example["label"],
                use_container_width=True,
                key=f"ex_{example['label']}",
                on_click=apply_example,
                args=(example,),
            )

    left, right = st.columns([1.15, 0.95], gap="large")

    with left:
        st.markdown(
            """
            <div class="panel">
              <div class="panel-title">Vehicle details</div>
              <div class="panel-hint">Start with brand & model — sensible fuel and engine defaults fill in for you.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("1 · Identity", expanded=True):
            brand = st.selectbox(
                "Brand",
                list(BRAND_MODELS.keys()),
                key="brand",
                help="Popular brands in the Sri Lankan used-car market.",
            )
            models = BRAND_MODELS[brand]
            if st.session_state.model not in models:
                st.session_state.model = models[0]
            model = st.selectbox("Model", models, key="model")
            sync_car_defaults(brand, model)
            year = st.slider(
                "Year of manufacture",
                2008,
                2025,
                key="year",
                help="Newer cars usually list higher, all else equal.",
            )

        with st.expander("2 · Specs & usage", expanded=True):
            mileage = st.slider(
                "Mileage (KM)",
                min_value=0,
                max_value=400000,
                step=1000,
                key="mileage",
                help="Drag to set odometer reading.",
            )
            st.caption(f"Selected mileage: **{int(mileage):,} km**")

            engine_cc = st.slider(
                "Engine capacity (cc)",
                min_value=0,
                max_value=6000,
                step=50,
                key="engine_cc",
                help="Electric cars often use 0 cc in this dataset.",
            )
            st.caption(f"Selected engine: **{int(engine_cc):,} cc**")

            c1, c2 = st.columns(2)
            with c1:
                fuel = st.selectbox(
                    "Fuel type",
                    ["Petrol", "Diesel", "Hybrid", "Electric"],
                    key="fuel",
                )
            with c2:
                transmission = st.selectbox(
                    "Transmission",
                    ["Automatic", "Manual", "Tiptronic"],
                    key="transmission",
                )
            condition = st.selectbox(
                "Condition",
                ["Used", "Reconditioned", "Brand New"],
                key="condition",
            )

        with st.expander("3 · Location & features", expanded=False):
            district = st.selectbox("District / city area", DISTRICTS, key="district")
            f1, f2 = st.columns(2)
            with f1:
                ac = st.selectbox("Air conditioning", ["Available", "Not Available"], key="ac")
                ps = st.selectbox("Power steering", ["Available", "Not Available"], key="ps")
            with f2:
                pm = st.selectbox("Power mirror", ["Available", "Not Available"], key="pm")
                pw = st.selectbox("Power window", ["Available", "Not Available"], key="pw")

        age = 2025 - int(year)
        st.caption(
            f"Summary: **{year} {brand} {model}** · {fuel} · {transmission} · "
            f"{int(mileage):,} km · {age} yr · {district}"
        )

        predict_clicked = st.button("Predict price", type="primary", use_container_width=True)

        if predict_clicked:
            payload = {
                "brand": brand,
                "model": model,
                "year_of_manufacture": int(year),
                "engine_cc": int(engine_cc),
                "fuel_type": fuel,
                "transmission": transmission,
                "mileage_km": int(mileage),
                "condition": condition,
                "district": district,
                "air_conditioning": ac,
                "power_steering": ps,
                "power_mirror": pm,
                "power_window": pw,
            }
            try:
                with st.spinner("Running ensemble model…"):
                    result = predict_price(payload)
                st.session_state.last_result = result
                st.session_state.last_payload = payload
                st.toast("Price ready")
            except FileNotFoundError:
                st.session_state.last_result = None
                st.session_state.last_payload = None
                st.error("Model artifact not found. Run `python src/train.py` first.")
            except Exception as exc:  # noqa: BLE001
                st.session_state.last_result = None
                st.session_state.last_payload = None
                st.error(f"Prediction failed: {exc}")

    with right:
        render_prediction_panel(metrics)

    with st.expander("About this project"):
        st.markdown(
            """
            **Problem:** Used-car buyers and sellers in Sri Lanka often struggle to judge a fair price
            across brands, districts and conditions.

            **Model:** Tuned **LightGBM** and **CatBoost** models combined in a voting/stacking ensemble,
            compared against Linear Regression and Decision Tree baselines.

            **Dataset:** Curated Sri Lankan used-car listings dataset (local market context).
            See `docs/DATA_CARD.md` and the repository README for the public dataset link.
            """
        )


def render_insights_page(metrics: dict | None) -> None:
    top_l, top_r = st.columns([0.78, 0.22])
    with top_l:
        render_hero(
            "ML evaluation & insights",
            "Evaluation matrices, metric choices, baselines, diagnostics charts, and modelling decisions.",
        )
    with top_r:
        st.write("")
        st.write("")
        st.button("← Back to predictor", use_container_width=True, on_click=go_to_predict)

    if st.session_state.last_result and st.session_state.last_payload:
        payload = st.session_state.last_payload
        result = st.session_state.last_result
        st.info(
            f"Latest prediction: **{format_lkr(result['predicted_price_lkr'])}** for a "
            f"{payload['year_of_manufacture']} {payload['brand']} {payload['model']} "
            f"in {payload['district']} · model `{result['model_name']}`"
        )

    tabs = st.tabs(
        [
            "Evaluation matrix",
            "Why these metrics",
            "Baseline comparison",
            "Diagnostics charts",
            "Model details",
            "Data & limitations",
        ]
    )

    test_matrix = load_csv(ROOT / "reports" / "evaluation_matrix_test.csv")
    full_matrix = load_csv(ROOT / "reports" / "evaluation_matrix.csv")
    baseline_df = load_csv(ROOT / "reports" / "baseline_vs_selected.csv")

    with tabs[0]:
        st.subheader("Test-set evaluation matrix")
        st.write(
            "This is a **regression** problem, so we report RMSE, MAE, MedAE, R² and MAPE — "
            "not accuracy or a confusion matrix."
        )
        if test_matrix is not None:
            if metrics and metrics["best_model"] in set(test_matrix["Model"]):
                st.caption(f"Selected by validation RMSE: `{metrics['best_model']}`")
            st.dataframe(format_metric_table(test_matrix), use_container_width=True, hide_index=True)
        else:
            st.warning("evaluation_matrix_test.csv not found. Run `python src/evaluate.py`.")

        if full_matrix is not None:
            st.markdown("#### Validation + test matrix")
            st.dataframe(format_metric_table(full_matrix), use_container_width=True, hide_index=True)

        if metrics:
            best_name = metrics["best_model"]
            best = metrics["test_metrics"][best_name]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Best model", best_name.replace("_", " ").title())
            m2.metric("RMSE", format_lkr(best["rmse_lkr"]))
            m3.metric("MAE", format_lkr(best["mae_lkr"]))
            m4.metric("R²", f"{best['r2']:.4f}")
            m5.metric("MAPE", f"{best['mape_pct']:.2f}%")

    with tabs[1]:
        st.subheader("Why these evaluation metrics?")
        st.markdown(
            """
| Metric | What it means | Why we use it here |
|---|---|---|
| **RMSE** | Penalises large mistakes more | Primary selection metric — a Rs. 5M miss matters more than several small ones |
| **MAE** | Average absolute error in LKR | Easy to explain; used as the uncertainty band in the predictor |
| **MedAE** | Typical absolute error | Robust to a few extreme listings |
| **R²** | Variance explained (0–1) | Compares models on the same data |
| **MAPE (%)** | Scale-free % error | Useful because prices span ~1M to 20M+ LKR |
            """
        )
        st.markdown(
            """
**Why not only R²?** R² can look strong while absolute rupee error is still large.
RMSE/MAE keep the business meaning (money).

**Why validation then test?**
- **Validation** — tune hyperparameters / choose the winning complex model
- **Test** — final unbiased estimate after selection
            """
        )

    with tabs[2]:
        st.subheader("Selected model vs baselines")
        if metrics:
            bc = metrics["baseline_comparison"]
            st.write(
                f"**Selected:** `{metrics['best_model']}` · "
                f"**RMSE improvement vs Linear Regression:** "
                f"**{bc['rmse_improvement_vs_linear_pct']}%**"
            )
            compare = pd.DataFrame(
                [
                    {
                        "Model": "Linear Regression (baseline)",
                        "RMSE (LKR)": bc["linear_regression_test"]["rmse_lkr"],
                        "MAE (LKR)": bc["linear_regression_test"]["mae_lkr"],
                        "R2": bc["linear_regression_test"]["r2"],
                        "MAPE (%)": bc["linear_regression_test"]["mape_pct"],
                    },
                    {
                        "Model": "Decision Tree (baseline)",
                        "RMSE (LKR)": bc["decision_tree_test"]["rmse_lkr"],
                        "MAE (LKR)": bc["decision_tree_test"]["mae_lkr"],
                        "R2": bc["decision_tree_test"]["r2"],
                        "MAPE (%)": bc["decision_tree_test"]["mape_pct"],
                    },
                    {
                        "Model": f"Selected ({metrics['best_model']})",
                        "RMSE (LKR)": bc["best_complex_test"]["rmse_lkr"],
                        "MAE (LKR)": bc["best_complex_test"]["mae_lkr"],
                        "R2": bc["best_complex_test"]["r2"],
                        "MAPE (%)": bc["best_complex_test"]["mape_pct"],
                    },
                ]
            )
            st.dataframe(format_metric_table(compare), use_container_width=True, hide_index=True)
        elif baseline_df is not None:
            st.dataframe(baseline_df, use_container_width=True, hide_index=True)

        st.markdown(
            """
**Selection rule:** lowest validation RMSE among complex models
(LightGBM, CatBoost, Voting, Stacking).

**Why stacking?** Combining LightGBM and CatBoost reduces reliance on one algorithm’s
inductive bias; a Ridge meta-learner learns how to weight their predictions.

**Why keep Linear Regression?** As a baseline only — it cannot capture brand × year × fuel
interactions as well as boosted trees.
            """
        )

        fig_path = ROOT / "reports" / "figures" / "05_baseline_vs_selected.png"
        if fig_path.exists():
            st.image(str(fig_path), use_container_width=True)

    with tabs[3]:
        st.subheader("Diagnostics & exploratory charts")
        fig_dir = ROOT / "reports" / "figures"
        for i in range(0, len(FIGURE_SPECS), 2):
            cols = st.columns(2)
            for col, (fname, title, caption) in zip(cols, FIGURE_SPECS[i : i + 2]):
                path = fig_dir / fname
                with col:
                    st.markdown(f"**{title}**")
                    if path.exists():
                        st.image(str(path), use_container_width=True)
                        st.caption(caption)
                    else:
                        st.warning(f"Missing: `{fname}`")

    with tabs[4]:
        st.subheader("Modelling pipeline & hyperparameters")
        st.markdown(
            """
| Choice | Reason |
|---|---|
| Sri Lankan used-car data | Local market context for brands, districts, and fuel mix |
| Target = `price_lkr` | Directly useful for buyers/sellers |
| Train / val / test split | Prevents leaking tuning into the final score |
| One-hot + scaling | Prepares mixed categorical/numeric tabular inputs |
| Optuna tuning | Systematic search for depth, learning rate, regularisation |
| Ensemble as final model | Meets the complex-model requirement and improves stability |
| Baseline comparison | Proves the complex model is justified |
            """
        )
        if metrics:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### LightGBM (Optuna best params)")
                st.json(metrics.get("lightgbm_best_params", {}))
            with c2:
                st.markdown("#### CatBoost (Optuna best params)")
                st.json(metrics.get("catboost_best_params", {}))

            if "n_rows_cleaned" in metrics:
                st.caption(f"Cleaned training rows: **{metrics['n_rows_cleaned']:,}**")

    with tabs[5]:
        st.subheader("Dataset context & evaluation limits")
        st.markdown(
            """
**How to read the figures**
1. RMSE comparison — lower bar is better; orange = selected
2. Metrics heatmap — greener relative score is better
3. Pred vs actual — points near the red diagonal are accurate
4. Residuals — centred near 0 means little systematic bias
5. Baseline vs selected — direct baseline gap
6. Brand / price distributions — dataset context

**Limitations**
- Metrics reflect **listing-style** prices, not guaranteed sold prices
- Market shocks (tax / import policy) can shift future prices
- MAPE is less stable on very cheap cars; RMSE/MAE remain primary
            """
        )
        explain_path = ROOT / "reports" / "EVALUATION_EXPLAINED.md"
        if explain_path.exists():
            with st.expander("Full written evaluation explanation"):
                st.markdown(explain_path.read_text(encoding="utf-8"))


def main() -> None:
    favicon = ASSETS / "favicon.svg"
    st.set_page_config(
        page_title="Sri Lanka Used Car Price Predictor",
        page_icon=str(favicon) if favicon.exists() else None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    init_state()
    inject_styles()
    metrics = load_metrics()

    if st.session_state.page == "insights":
        render_insights_page(metrics)
    else:
        render_predict_page(metrics)


if __name__ == "__main__":
    main()
