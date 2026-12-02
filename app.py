import streamlit as st
import pandas as pd
import numpy as np
import requests
import sqlite3
import json
import joblib
import hashlib
import html as htmllib
from datetime import datetime, timezone, timedelta
from pathlib import Path
import shap
from fpdf import FPDF

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "mindcare.db"
API_URL = "http://127.0.0.1:8000"
IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(
    page_title="MindCare — Student Wellbeing",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================== DESIGN SYSTEM =====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap');

:root {
    --bg:#F3F6F9; --surface:#FFFFFF; --ink:#16202E; --muted:#64748B; --line:#E3E9F0;
    --teal:#0E7C7B; --teal-d:#0A3F44; --teal-l:#E3F4F2;
    --low:#2FA36B; --mod:#E8A317; --high:#E5484D;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important; color: var(--ink) !important;
    font-family: 'Figtree', sans-serif !important;
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 3.6rem !important; padding-bottom: 2.5rem !important; max-width: 1180px; }

h1, h2, h3, h4 {
    font-family: 'Bricolage Grotesque', sans-serif !important;
    color: var(--ink) !important; letter-spacing: -0.02em; font-weight: 700 !important;
}
.stMarkdown p, label p, label { color: var(--ink); font-family: 'Figtree', sans-serif; }
[data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important; border: 1px solid var(--line) !important;
    border-radius: 16px !important; padding: 0.4rem 0.6rem !important;
    box-shadow: 0 1px 2px rgba(16,32,46,.04);
}

:root { color-scheme: light; }
div[data-baseweb="input"], div[data-baseweb="base-input"], .stSelectbox div[data-baseweb="select"] > div {
    background: #fff !important; color: var(--ink) !important;
    border: 1px solid #CBD5E1 !important; border-radius: 10px !important; box-shadow: none !important;
}
div[data-baseweb="base-input"] { border: none !important; }
.stTextInput input {
    background: #fff !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
    border: none !important; box-shadow: none !important;
}
div[data-baseweb="input"]:focus-within { border-color: var(--teal) !important; box-shadow: 0 0 0 3px var(--teal-l) !important; }
div[data-baseweb="input"] button { background: transparent !important; border: none !important; }
div[data-baseweb="input"] button svg { fill: var(--muted) !important; color: var(--muted) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="menu"] { background: #fff !important; }
div[data-baseweb="popover"] li { color: var(--ink) !important; }
[data-testid="stCaptionContainer"] { opacity: 1 !important; }

.stButton > button, .stDownloadButton > button {
    border-radius: 10px !important; font-weight: 600 !important; padding: 0.55rem 1.3rem !important;
    font-family: 'Figtree', sans-serif !important; transition: transform .12s ease, box-shadow .12s ease;
    line-height: 1.4 !important; min-height: 42px !important;
}
.stButton > button[kind="primary"] {
    background: var(--teal) !important; border: 1px solid var(--teal) !important; color: #fff !important;
}
.stButton > button[kind="primary"]:hover { background: #0B6665 !important; box-shadow: 0 6px 16px rgba(14,124,123,.28); }
.stButton > button:not([kind="primary"]), .stDownloadButton > button {
    background: #fff !important; border: 1px solid var(--line) !important; color: var(--ink) !important;
}
.stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover { border-color: var(--teal) !important; color: var(--teal) !important; }

button[data-baseweb="tab"], button[role="tab"] { background: transparent !important; }
button[data-baseweb="tab"] p, button[role="tab"] p, button[role="tab"] div { color: #64748B !important; font-weight: 600 !important; }
button[role="tab"][aria-selected="true"] p, button[role="tab"][aria-selected="true"] div { color: var(--teal) !important; }
[data-baseweb="tab-highlight"], [data-testid="stTabs"] [role="tablist"] > div[aria-hidden="true"]:not([data-baseweb="tab-border"]) {
    background: var(--teal) !important; background-color: var(--teal) !important; height: 3px !important;
}
[data-baseweb="tab-border"] { background: var(--line) !important; background-color: var(--line) !important; height: 1px !important; }

div[role="radiogroup"] { display: flex; flex-wrap: wrap; gap: .45rem !important; margin-top: .25rem; }
div[role="radiogroup"] > label {
    background: var(--bg); border: 1px solid var(--line); border-radius: 999px;
    padding: .32rem .95rem !important; cursor: pointer; transition: all .12s ease; margin: 0 !important;
}
div[role="radiogroup"] > label > div:first-child { display: none !important; }
div[role="radiogroup"] > label p { font-size: .88rem; font-weight: 500; }
div[role="radiogroup"] > label:hover { border-color: var(--teal); }
div[role="radiogroup"] > label:has(input:checked) { background: var(--teal); border-color: var(--teal); }
div[role="radiogroup"] > label:has(input:checked) p { color: #fff !important; }

section[data-testid="stSidebar"] { background: var(--teal-d) !important; }
section[data-testid="stSidebar"] * { color: #D6ECEA !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,.08) !important; border: 1px solid rgba(255,255,255,.25) !important; width: 100%;
}
section[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,.16) !important; }

.brand { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.35rem; color: #fff !important; letter-spacing: -0.02em; }
.brand b { color: #5EEAD4 !important; }
.userchip { display:flex; gap:.7rem; align-items:center; margin: 1.2rem 0 .8rem; }
.avatar { width:38px; height:38px; border-radius:50%; background:#5EEAD4; color:#0A3F44 !important; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.85rem; flex-shrink:0; }
.userchip .nm { font-weight:600; line-height:1.2; color:#fff !important; font-size:.92rem; }
.userchip .rl { font-size:.75rem; opacity:.75; }

.hero {
    background: radial-gradient(1200px 400px at 90% -10%, #14A39F 0%, rgba(20,163,159,0) 60%), var(--teal-d);
    border-radius: 22px; padding: 2.6rem 2.4rem; color: #fff; height: 100%;
}
.hero h1 { color:#fff !important; font-size: 2.4rem; line-height: 1.1; margin: 0 0 .9rem; text-wrap: balance; }
.hero p { color: #C5E4E1 !important; font-size: 1.02rem; line-height: 1.55; max-width: 46ch; margin: 0 0 1.4rem; }
.hero .pt { display:flex; gap:.8rem; align-items:flex-start; margin-top: 1rem; }
.hero .pt .ic { width:34px; height:34px; border-radius:10px; background:rgba(255,255,255,.12); display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.hero .pt div div { color:#fff !important; font-weight:600; }
.hero .pt div span { color:#A9D4D0 !important; font-size:.9rem; }
.hero.slim { padding: 1.8rem 2rem; margin-bottom: 1.4rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; }
.hero.slim h1 { font-size: 2rem; margin-bottom: .4rem; }
.hero.slim p { margin: 0; }

.streak-row { display:flex; gap:.75rem; }
.streak-pill { background:rgba(255,255,255,.13); border:1px solid rgba(255,255,255,.22); border-radius:14px; padding:.65rem 1rem; text-align:center; min-width:110px; }
.streak-pill .sv { font-family:'Bricolage Grotesque',sans-serif; font-size:1.45rem; font-weight:700; color:#5EEAD4 !important; line-height:1.1; }
.streak-pill .sl { font-size:.75rem; color:#D6ECEA !important; margin-top:.15rem; }

.note { background:var(--teal-l); border-radius:12px; padding:.85rem 1rem; font-size:.88rem; color:#0A4B4A; margin-top:.8rem; line-height:1.6; }
.note code { background:#fff; border-radius:6px; padding:1px 6px; color:var(--teal-d); }

.stepper { display:flex; align-items:center; gap:.7rem; margin: .2rem 0 1.1rem; }
.stepper i { flex:0 0 46px; height:2px; background:var(--line); }
.stp { display:flex; align-items:center; gap:.55rem; font-weight:600; color:var(--muted); font-size:.92rem; }
.stp span { width:28px; height:28px; border-radius:50%; border:1.5px solid var(--line); display:flex; align-items:center; justify-content:center; font-size:.8rem; background:#fff; }
.stp.on { color:var(--ink); }
.stp.on span { background:var(--teal); border-color:var(--teal); color:#fff; }
.stp.done span { background:var(--teal-l); border-color:var(--teal); color:var(--teal); }

.qt { font-weight:600; font-size:1rem; margin:0; }
.qh { color:var(--muted); font-size:.84rem; margin:.1rem 0 .35rem; }

.gauge { background:var(--surface); border:1px solid var(--line); border-radius:18px; padding:1.4rem 1.2rem 1.5rem; text-align:center; height:100%; }
.gauge svg { width:100%; max-width:260px; }
.g-label { font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.9rem; letter-spacing:-0.02em; margin-top:-.4rem; }
.g-sub { color:var(--muted); font-size:.88rem; margin-top:.15rem; }

.dims { background:var(--surface); border:1px solid var(--line); border-radius:18px; padding:1.3rem 1.5rem; height:100%; }
.dims h4 { margin:0 0 1rem; font-size:1.05rem; }
.dim { margin-bottom:.95rem; }
.dim .top { display:flex; justify-content:space-between; font-size:.88rem; font-weight:500; margin-bottom:.35rem; }
.dim .top b { font-weight:600; }
.bar { height:9px; background:var(--bg); border-radius:99px; overflow:hidden; }
.bar > div { height:100%; border-radius:99px; }

.shap-card { background:var(--surface); border:1px solid var(--line); border-radius:18px; padding:1.3rem 1.5rem; margin-top:1rem; }
.shap-row { display:flex; align-items:center; justify-content:space-between; padding:.5rem 0; border-bottom:1px solid var(--line); font-size:.9rem; }
.shap-row:last-child { border-bottom:none; }
.shap-pill { font-size:.78rem; font-weight:600; padding:.2rem .65rem; border-radius:99px; }
.shap-up { background:#FDE8E8; color:#B42318; }
.shap-down { background:#DCFCE7; color:#15803D; }

.crisis-box { background:#FFF5F5; border:1px solid #FECACA; border-left:5px solid var(--high); border-radius:16px; padding:1.2rem 1.4rem; margin:1rem 0; }
.crisis-box h4 { color:#991B1B !important; margin:0 0 .35rem; }
.crisis-box p { color:#7F1D1D !important; font-size:.92rem; margin:0; line-height:1.55; }

.breath-wrap { display:flex; align-items:center; gap:1.5rem; background:var(--surface); border:1px solid var(--line); border-radius:16px; padding:1.2rem 1.5rem; margin-top:.8rem; }
.breath-circle {
    width:72px; height:72px; border-radius:50%; background:var(--teal-l); border:3px solid var(--teal);
    display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.75rem; color:var(--teal-d);
    animation: boxBreath 16s infinite ease-in-out; flex-shrink:0;
}
@keyframes boxBreath {
    0%, 100% { transform: scale(0.85); background:#E3F4F2; }
    25% { transform: scale(1.18); background:#99F6E4; }
    50% { transform: scale(1.18); background:#99F6E4; }
    75% { transform: scale(0.85); background:#E3F4F2; }
}

.tip { display:flex; gap:1rem; background:var(--surface); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.3rem; margin-bottom:.8rem; }
.tip .tic { width:44px; height:44px; border-radius:12px; background:var(--teal-l); display:flex; align-items:center; justify-content:center; font-size:1.3rem; flex-shrink:0; }
.tip h4 { margin:0 0 .3rem; font-size:1.02rem; }
.tip ul { margin:0; padding-left:1.1rem; color:#334155; font-size:.92rem; line-height:1.55; }

.kpi { background:var(--surface); border:1px solid var(--line); border-radius:16px; padding:1.2rem 1.4rem; }
.kpi .v { font-family:'Bricolage Grotesque',sans-serif; font-size:2.1rem; font-weight:700; letter-spacing:-0.03em; line-height:1.1; }
.kpi .l { color:var(--muted); font-size:.88rem; margin-top:.25rem; }
.alert { display:flex; gap:.9rem; align-items:center; background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--high); border-radius:14px; padding:.85rem 1.1rem; margin-bottom:.6rem; }
.alert.esc { background:#FFF5F5; }
.alert .av { width:40px; height:40px; border-radius:50%; background:#FDE8E8; color:#B42318; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.85rem; flex-shrink:0; }
.alert .nm { font-weight:600; }
.alert .mt { color:var(--muted); font-size:.82rem; }
.badge { margin-left:auto; font-size:.76rem; font-weight:600; padding:.25rem .65rem; border-radius:99px; background:#FDE8E8; color:#B42318; white-space:nowrap; }
.badge.esc { background:var(--high); color:#fff; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
""", unsafe_allow_html=True)


def md(s: str):
    st.markdown(s, unsafe_allow_html=True)


def esc(s) -> str:
    return htmllib.escape(str(s))


def initials(name: str) -> str:
    parts = [p for p in str(name).replace("(", " ").split() if p]
    return "".join(p[0] for p in parts[:2]).upper() or "?"


def now_ist_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %I:%M:%S %p IST")


# ===================== DATA LAYER =====================
def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


def ensure_local_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT, role TEXT, full_name TEXT)")
    cur.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT, timestamp TEXT, inputs TEXT, predicted_stress TEXT, confidence REAL, alert_triggered INTEGER DEFAULT 0)")
    if cur.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        cur.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", [
            ("student1", hash_pw("pass123"), "student", "Aarav Sharma (5th Sem CSE)"),
            ("student2", hash_pw("pass123"), "student", "Priya Verma (5th Sem AIML)"),
            ("counselor1", hash_pw("admin123"), "counselor", "Dr. R. K. Gupta (Campus Wellness)")
        ])
    conn.commit()
    conn.close()


ensure_local_db()


@st.cache_resource
def load_local_model():
    m = joblib.load(ARTIFACT_DIR / "stress_model.joblib")
    with open(ARTIFACT_DIR / "metadata.json") as f:
        meta = json.load(f)
    return m, meta


local_model, local_meta = load_local_model()

FEATURE_LABELS = {
    "anxiety": "Anxiety & nervous tension",
    "depression": "Low mood",
    "headache_frequency": "Tension headaches",
    "sleep_deprivation": "Sleep disruptions",
    "academic_workload": "Academic workload",
    "exam_panic": "Exam panic",
    "poor_living_condition": "Living environment",
    "lack_of_social_support": "Low social support",
    "peer_competition_pressure": "Peer competition",
    "future_career_worry": "Career worry",
    "financial_hardship": "Financial strain",
    "physical_exhaustion": "Physical exhaustion"
}


def compute_shap_drivers(inputs_dict: dict):
    ordered = list(local_meta["features"].keys())
    df_in = pd.DataFrame([[inputs_dict.get(f, 1) for f in ordered]], columns=ordered)
    pred_idx = int(local_model.predict(df_in)[0])

    bg = pd.DataFrame([[2] * len(ordered)], columns=ordered)
    try:
        explainer = shap.TreeExplainer(local_model)
        sv = explainer.shap_values(df_in)
        if isinstance(sv, list):
            vals = sv[pred_idx][0]
        elif len(np.array(sv).shape) == 3:
            vals = sv[0, :, pred_idx]
        else:
            vals = sv[0]
    except Exception:
        explainer = shap.KernelExplainer(local_model.predict_proba, bg)
        sv = explainer.shap_values(df_in, nsamples=50)
        if isinstance(sv, list):
            vals = sv[pred_idx][0]
        else:
            vals = sv[0, :, pred_idx]

    drivers = []
    for feat, impact in zip(ordered, vals):
        drivers.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "value": inputs_dict.get(feat, 1),
            "impact": float(impact)
        })
    drivers.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return drivers[:5]


def generate_pdf_report(user_name: str, label: str, conf: float, dims: dict, drivers: list) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(10, 63, 68)
    pdf.cell(0, 12, "MindCare Student Wellbeing Report", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 6, f"Student: {user_name}  |  Generated: {now_ist_str()}", ln=True)
    pdf.ln(6)

    pdf.set_fill_color(227, 244, 242)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(22, 32, 46)
    pdf.cell(0, 12, f"  Overall Assessment: {label} Stress ({conf}% Model Confidence)", ln=True, fill=True)
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Stress Dimension Breakdown (Scale 0 - 5)", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for d_name, d_val in dims.items():
        pdf.cell(0, 7, f"   - {d_name}: {d_val} / 5.0", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Key Factors Driving This Result (SHAP Explainable AI)", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for d in drivers:
        direction = "Increased stress risk" if d["impact"] > 0 else "Reduced stress risk"
        pdf.cell(0, 7, f"   - {d['label']} (Score: {d['value']}/5): {direction} ({d['impact']:+.3f})", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Confidential Support & Helplines (India)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, "Tele-MANAS (24/7 Govt. of India Mental Health Helpline): Call 14416 or 1-800-891-4416.\nDisclaimer: This AI assessment is an early-warning wellness aid and not a clinical medical diagnosis.")

    return bytes(pdf.output())


def get_student_wellness_metrics(username: str):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT timestamp, predicted_stress FROM predictions WHERE student_id=? ORDER BY id DESC",
        (username,)
    ).fetchall()
    conn.close()

    if not rows:
        return 85, 0

    score_map = {"Low": 92, "Moderate": 64, "High": 32}
    recent_scores = [score_map.get(r[1], 70) for r in rows[:4]]
    wellness_score = round(sum(recent_scores) / len(recent_scores))

    unique_days = sorted({r[0][:10] for r in rows}, reverse=True)
    streak = len(unique_days)
    return wellness_score, streak


def check_api_online():
    try:
        return requests.get(f"{API_URL}/health", timeout=0.6).status_code == 200
    except Exception:
        return False


api_online = check_api_online()

if "user" not in st.session_state:
    st.session_state.user = None
if "step" not in st.session_state:
    st.session_state.step = 1
if "survey_inputs" not in st.session_state:
    st.session_state.survey_inputs = {}
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "show_metrics" not in st.session_state:
    st.session_state.show_metrics = False


def render_model_metrics_page():
    best_name = local_meta.get("best_model", "Logistic Regression")
    comp = local_meta.get("model_comparison", {})
    best_metrics = comp.get(best_name, {})
    acc = best_metrics.get("Accuracy (%)", local_meta.get("test_accuracy", 0))
    prec = best_metrics.get("Precision (%)", 0)
    rec = best_metrics.get("Recall (%)", 0)
    f1 = best_metrics.get("F1-Score (%)", 0)
    total_rows = local_meta.get("total_training_records", 1821)

    md("""
    <div class="hero slim">
        <div>
            <h1>Model Performance & Dataset Architecture</h1>
            <p>Active classifier metrics, cross-validated algorithm comparison, and training corpus details.</p>
        </div>
    </div>
    """)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi"><div class="v" style="color:var(--teal)">{acc}%</div><div class="l">Test Accuracy</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi"><div class="v">{prec}%</div><div class="l">Weighted Precision</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi"><div class="v">{rec}%</div><div class="l">Weighted Recall</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi"><div class="v" style="color:var(--low)">{f1}%</div><div class="l">Weighted F1-Score</div></div>', unsafe_allow_html=True)

    md("<div style='height:1.1rem'></div>")

    c_mod, c_data = st.columns(2, gap="medium")
    with c_mod:
        with st.container(border=True):
            st.markdown("#### 🧠 Active Deployed Classifier")
            st.markdown(f"**Winning Model:** `{best_name}`")
            st.markdown("""
            - **Selection Metric:** Highest 5-fold stratified cross-validated **Weighted F1-Score**.
            - **Hyperparameter Tuning:** `GridSearchCV` (5 folds) with `class_weight='balanced'` to handle class distribution skew.
            - **Output Classes:** 3-level classification — `0: Low Stress`, `1: Moderate Stress`, `2: High Stress`.
            - **Explainability:** `SHAP` (SHapley Additive exPlanations) calculates per-feature impact on every prediction.
            """)

    with c_data:
        with st.container(border=True):
            st.markdown("#### 📊 Training Corpus & Harmonization")
            st.markdown(f"**Unified Dataset:** `{total_rows:,} student records` (80% Train / 20% Stratified Test)")
            st.markdown("""
            - **1. `StressLevelDataset.csv` (1,200 rows):** Primary 12-feature survey calibrated on a `0–5` severity scale.
            - **2. `student_stress.csv` (520 rows):** 1–5 Likert survey with inverted sleep and social indicators normalized to `0–5`.
            - **3. `Student Mental health.csv` (101 rows):** Clinical symptom records (`Depression`, `Anxiety`, `Panic Attack`) encoded with class-median imputation.
            """)

    md("<div style='height:.8rem'></div>")
    st.subheader("Multi-Model Benchmark Comparison")
    if comp:
        df_comp = pd.DataFrame.from_dict(comp, orient="index")
        col_tbl, col_cht = st.columns([1.2, 1], gap="medium")
        with col_tbl:
            st.dataframe(df_comp, use_container_width=True)
        with col_cht:
            st.bar_chart(df_comp[["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-Score (%)"]], height=230)


# ===================== TOP BAR & SIDEBAR NAVIGATION =====================
top_l, top_r = st.columns([4.2, 1.3])
with top_r:
    btn_label = "← Back to App" if st.session_state.show_metrics else "📊 Model & Metrics"
    if st.button(btn_label, use_container_width=True, key="top_metrics_toggle"):
        st.session_state.show_metrics = not st.session_state.show_metrics
        st.rerun()

md("<div style='height:0.6rem'></div>")

with st.sidebar:
    md('<div class="brand">Mind<b>Care</b></div>')
    if st.session_state.user is not None:
        u = st.session_state.user
        md(f"""
        <div class="userchip">
            <div class="avatar">{esc(initials(u['full_name']))}</div>
            <div><div class="nm">{esc(u['full_name'])}</div><div class="rl">{esc(u['role'].capitalize())}</div></div>
        </div>
        """)
    else:
        md("<div style='height:1rem'></div>")

    if st.button("🏠 Main Workspace", key="side_home_btn"):
        st.session_state.show_metrics = False
        st.rerun()
    if st.button("📊 Model & Metrics", key="side_metrics_btn"):
        st.session_state.show_metrics = True
        st.rerun()

    st.divider()
    st.caption(f"Model: {local_meta.get('best_model')}")
    st.caption(f"Accuracy: {local_meta.get('test_accuracy')}% | {local_meta.get('total_training_records', 1821)} rows")

    if st.session_state.user is not None:
        if st.button("Sign out", key="side_signout"):
            st.session_state.user = None
            st.session_state.prediction_result = None
            st.session_state.show_metrics = False
            st.session_state.step = 1
            st.rerun()

if st.session_state.show_metrics:
    render_model_metrics_page()
    st.stop()


# ===================== LOGIN & REGISTRATION =====================
if st.session_state.user is None:
    col_hero, col_auth = st.columns([1.15, 1], gap="large")

    with col_hero:
        md("""
        <div class="hero">
            <div class="brand" style="margin-bottom:2.2rem">Mind<b>Care</b></div>
            <h1>Notice stress early. Get support before it piles up.</h1>
            <p>A two-minute check-in that reads your sleep, workload and mood together, then points you to what will help most this week.</p>
            <div class="pt"><div class="ic">🌙</div><div><div>Private by design</div><span>Your answers stay with you and your campus counselor.</span></div></div>
            <div class="pt"><div class="ic">📈</div><div><div>See your semester at a glance</div><span>Track how stress moves between exams and assignments.</span></div></div>
            <div class="pt"><div class="ic">🤝</div><div><div>Counselors are looped in when it matters</div><span>Repeated high-stress results are flagged for a check-in.</span></div></div>
        </div>
        """)

    with col_auth:
        md("<h2 style='margin:.4rem 0 .2rem'>Welcome back</h2>")
        st.caption("Sign in to continue, or create an account.")
        tab_login, tab_reg = st.tabs(["Sign in", "Create account"])
        with tab_login:
            with st.container(border=True):
                uname = st.text_input("Username", key="login_user")
                passwd = st.text_input("Password", type="password", key="login_pass")
                if st.button("Sign in", type="primary", use_container_width=True):
                    user_data = None
                    if api_online:
                        r = requests.post(f"{API_URL}/login", json={"username": uname.strip(), "password": passwd.strip()})
                        if r.status_code == 200:
                            user_data = r.json()
                    else:
                        conn = sqlite3.connect(DB_PATH)
                        row = conn.execute("SELECT username, role, full_name FROM users WHERE username=? AND password_hash=?", (uname.strip(), hash_pw(passwd.strip()))).fetchone()
                        conn.close()
                        if row:
                            user_data = {"username": row[0], "role": row[1], "full_name": row[2]}

                    if user_data:
                        st.session_state.user = user_data
                        st.rerun()
                    else:
                        st.error("That username or password didn't match. Check both and try again.")

        with tab_reg:
            with st.container(border=True):
                new_name = st.text_input("Full name")
                new_user = st.text_input("Choose a username")
                new_pass = st.text_input("Choose a password", type="password")
                new_role = st.selectbox("I am a", ["student", "counselor"])
                if st.button("Create account", use_container_width=True):
                    if not new_name or not new_user or not new_pass:
                        st.warning("Fill in all fields to continue.")
                    else:
                        conn = sqlite3.connect(DB_PATH)
                        try:
                            conn.execute("INSERT INTO users VALUES (?, ?, ?, ?)", (new_user.strip(), hash_pw(new_pass.strip()), new_role, new_name.strip()))
                            conn.commit()
                            st.success("Account created. Switch to Sign in.")
                        except sqlite3.IntegrityError:
                            st.error("That username is taken. Try another.")
                        finally:
                            conn.close()

        md(f"""
        <div class="note">
            <b>Try a demo account</b><br>
            Student: <code>student1</code> / <code>pass123</code><br>
            Counselor: <code>counselor1</code> / <code>admin123</code><br>
            <span style="opacity:.75">Backend: {'FastAPI (port 8000)' if api_online else 'Local ML engine'}</span>
        </div>
        """)
    st.stop()

# ===================== COUNSELOR DASHBOARD =====================
user = st.session_state.user

if user["role"] == "counselor":
    md("""
    <div class="hero slim">
        <div>
            <h1>Campus wellness overview</h1>
            <p>Who needs a check-in, and how stress is trending across students.</p>
        </div>
    </div>
    """)
    tab_overview, tab_model = st.tabs(["Alerts & trends", "Model benchmark"])

    with tab_overview:
        if api_online:
            stats = requests.get(f"{API_URL}/stats").json()
            alerts = requests.get(f"{API_URL}/alerts").json().get("alerts", [])
        else:
            conn = sqlite3.connect(DB_PATH)
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            d_rows = conn.execute("SELECT predicted_stress, COUNT(*) FROM predictions GROUP BY predicted_stress").fetchall()
            a_rows = conn.execute("SELECT p.id, p.student_id, u.full_name, p.timestamp, p.predicted_stress, p.confidence, p.alert_triggered FROM predictions p LEFT JOIN users u ON p.student_id = u.username WHERE p.alert_triggered=1 OR p.predicted_stress='High' ORDER BY p.id DESC LIMIT 20").fetchall()
            conn.close()
            stats = {"total": total, "distribution": {r[0]: r[1] for r in d_rows}}
            alerts = [{"id": r[0], "student_id": r[1], "full_name": r[2] or r[1], "timestamp": r[3], "stress": r[4], "confidence": round(r[5]*100, 2), "escalated": bool(r[6])} for r in a_rows]

        k1, k2, k3 = st.columns(3)
        k1.markdown(f'<div class="kpi"><div class="v">{stats.get("total", 0)}</div><div class="l">Assessments completed</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi"><div class="v" style="color:var(--high)">{len(alerts)}</div><div class="l">Students flagged high risk</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi"><div class="v" style="color:var(--teal)">{local_meta.get("test_accuracy")}%</div><div class="l">Model accuracy</div></div>', unsafe_allow_html=True)

        md("<div style='height:1.2rem'></div>")
        col_c, col_a = st.columns([1, 1.3], gap="large")
        with col_c:
            st.subheader("Stress distribution")
            dist = stats.get("distribution", {})
            if dist:
                st.bar_chart(pd.DataFrame(list(dist.items()), columns=["Category", "Count"]).set_index("Category"), color="#0E7C7B")
            else:
                st.info("No assessments yet. Results will appear here once students submit one.")

        with col_a:
            st.subheader("Needs a check-in")
            if alerts:
                for a in alerts:
                    cls = "alert esc" if a["escalated"] else "alert"
                    badge = '<span class="badge esc">Repeated high stress</span>' if a["escalated"] else '<span class="badge">High stress</span>'
                    md(f"""
                    <div class="{cls}">
                        <div class="av">{esc(initials(a['full_name']))}</div>
                        <div><div class="nm">{esc(a['full_name'])}</div>
                        <div class="mt">{esc(a['student_id'])} · {esc(a['timestamp'])} · {a['confidence']}% confidence</div></div>
                        {badge}
                    </div>
                    """)
            else:
                st.success("No students need follow-up right now.")

    with tab_model:
        st.subheader("Model comparison")
        comp = local_meta.get("model_comparison", {})
        if comp:
            st.dataframe(pd.DataFrame.from_dict(comp, orient="index"), use_container_width=True)
        st.caption(f"Trained on {local_meta.get('total_training_records')} records.")
    st.stop()

# ===================== STUDENT PORTAL =====================
first_name = user["full_name"].split()[0]
wellness_score, check_in_streak = get_student_wellness_metrics(user["username"])

md(f"""
<div class="hero slim">
    <div>
        <h1>Hi {esc(first_name)}, how's this week been?</h1>
        <p>Two short steps, about a minute. Answer for the past two weeks.</p>
    </div>
    <div class="streak-row">
        <div class="streak-pill"><div class="sv">{wellness_score}/100</div><div class="sl">Wellness Score</div></div>
        <div class="streak-pill"><div class="sv">🔥 {check_in_streak}</div><div class="sl">Check-in Streak</div></div>
    </div>
</div>
""")

tab_survey, tab_traj = st.tabs(["Check-in", "My semester"])

SEVERITY_OPTIONS = [0, 1, 3, 4, 5]
SEVERITY_LABELS = {0: "None", 1: "Mild", 3: "Moderate", 4: "Severe", 5: "Extreme"}
FREQUENCY_OPTIONS = [0, 1, 3, 5]
FREQUENCY_LABELS = {0: "Never", 1: "1–2 days/wk", 3: "3–4 days/wk", 5: "Daily"}
WORKLOAD_OPTIONS = [0, 2, 4, 5]
WORKLOAD_LABELS = {0: "Light", 2: "Balanced", 4: "Demanding", 5: "Crushing"}
SUPPORT_OPTIONS = [0, 2, 4, 5]
SUPPORT_LABELS = {0: "Strong", 2: "Moderate", 4: "Limited", 5: "Isolated"}
LIVING_OPTIONS = [0, 2, 4, 5]
LIVING_LABELS = {0: "Peaceful", 2: "Adequate", 4: "Noisy", 5: "Disruptive"}
FINANCE_OPTIONS = [0, 2, 4, 5]
FINANCE_LABELS = {0: "Secure", 2: "Tight", 4: "Strained", 5: "Critical"}


def question(title, hint, options, labels, key):
    with st.container(border=True):
        md(f'<p class="qt">{title}</p><p class="qh">{hint}</p>')
        return st.radio(title, options, format_func=lambda x: labels[x], horizontal=True,
                        label_visibility="collapsed", key=key)


def stepper(step):
    def dot(n, label):
        state = "done" if step > n else ("on" if step == n else "")
        mark = "✓" if step > n else str(n)
        return f'<div class="stp {state}"><span>{mark}</span>{label}</div>'
    md(f'<div class="stepper">{dot(1, "Mind & body")}<i></i>{dot(2, "Life & environment")}</div>')


def gauge(label, conf):
    frac = {"Low": 0.18, "Moderate": 0.55, "High": 0.92}.get(label, 0.5)
    col = {"Low": "#2FA36B", "Moderate": "#E8A317", "High": "#E5484D"}.get(label, "#0E7C7B")
    L = 251.3
    return (
        '<div class="gauge"><svg viewBox="0 0 200 112">'
        '<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#E3E9F0" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="{col}" stroke-width="14" stroke-linecap="round" stroke-dasharray="{frac * L:.1f} {L}"/>'
        f'</svg><div class="g-label" style="color:{col}">{esc(label)} stress</div>'
        f'<div class="g-sub">Model confidence {conf}%</div></div>'
    )


def dim_bar(name, score):
    pct = min(max(score / 5, 0), 1) * 100
    col = "#2FA36B" if score < 2 else ("#E8A317" if score < 3.5 else "#E5484D")
    return (f'<div class="dim"><div class="top"><span>{name}</span><b>{score}</b></div>'
            f'<div class="bar"><div style="width:{pct:.0f}%;background:{col}"></div></div></div>')


def tip(icon, title, items):
    lis = "".join(f"<li>{i}</li>" for i in items)
    md(f'<div class="tip"><div class="tic">{icon}</div><div><h4>{title}</h4><ul>{lis}</ul></div></div>')


with tab_survey:
    stepper(st.session_state.step)

    if st.session_state.step == 1:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            anxiety = question("Anxiety & nervous tension", "Feeling on edge or unable to switch off", SEVERITY_OPTIONS, SEVERITY_LABELS, "anx")
            depression = question("Low mood", "Feeling down, flat or hopeless", SEVERITY_OPTIONS, SEVERITY_LABELS, "dep")
            headache = question("Tension headaches", "How often in a typical week", FREQUENCY_OPTIONS, FREQUENCY_LABELS, "hd")
        with c2:
            sleep = question("Sleep disruptions", "Trouble falling or staying asleep", FREQUENCY_OPTIONS, FREQUENCY_LABELS, "slp")
            workload = question("Academic workload", "How heavy coursework feels right now", WORKLOAD_OPTIONS, WORKLOAD_LABELS, "wk")
            exam = question("Exam panic", "Dread or blanking around tests", SEVERITY_OPTIONS, SEVERITY_LABELS, "ex")

        if st.button("Next: life & environment", type="primary"):
            st.session_state.survey_inputs.update({
                "anxiety": anxiety, "depression": depression, "headache_frequency": headache,
                "sleep_deprivation": sleep, "academic_workload": workload, "exam_panic": exam
            })
            st.session_state.step = 2
            st.rerun()

    elif st.session_state.step == 2:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            living = question("Living environment", "Quiet, noise and space where you stay", LIVING_OPTIONS, LIVING_LABELS, "liv")
            support = question("Social support", "Friends or family you can lean on", SUPPORT_OPTIONS, SUPPORT_LABELS, "sup")
            peer = question("Peer competition", "Pressure from comparing with classmates", SEVERITY_OPTIONS, SEVERITY_LABELS, "pr")
        with c2:
            career = question("Career worry", "Concern about placements and the future", SEVERITY_OPTIONS, SEVERITY_LABELS, "car")
            finance = question("Financial strain", "Fees, rent and day-to-day costs", FINANCE_OPTIONS, FINANCE_LABELS, "fin")
            exhaustion = question("Physical exhaustion", "Feeling drained even after rest", FREQUENCY_OPTIONS, FREQUENCY_LABELS, "exh")

        b1, b2, _ = st.columns([1, 2, 5])
        with b1:
            if st.button("Back"):
                st.session_state.step = 1
                st.rerun()
        with b2:
            if st.button("See my results", type="primary"):
                st.session_state.survey_inputs.update({
                    "poor_living_condition": living, "lack_of_social_support": support,
                    "peer_competition_pressure": peer, "future_career_worry": career,
                    "financial_hardship": finance, "physical_exhaustion": exhaustion
                })
                payload = {"student_id": user["username"], "inputs": st.session_state.survey_inputs}
                if api_online:
                    res = requests.post(f"{API_URL}/predict", json=payload).json()
                    st.session_state.prediction_result = res
                else:
                    ordered = list(local_meta["features"].keys())
                    df_in = pd.DataFrame([[st.session_state.survey_inputs.get(f, 1) for f in ordered]], columns=ordered)
                    idx = int(local_model.predict(df_in)[0])
                    conf = float(local_model.predict_proba(df_in).max())
                    lbl = local_meta["classes"][idx]
                    now = now_ist_str()
                    conn = sqlite3.connect(DB_PATH)
                    last = conn.execute("SELECT predicted_stress FROM predictions WHERE student_id=? ORDER BY id DESC LIMIT 1", (user["username"],)).fetchone()
                    alert = 1 if (lbl == "High" and last and last[0] == "High") else 0
                    conn.execute("INSERT INTO predictions (student_id, timestamp, inputs, predicted_stress, confidence, alert_triggered) VALUES (?, ?, ?, ?, ?, ?)",
                                 (user["username"], now, json.dumps(st.session_state.survey_inputs), lbl, conf, alert))
                    conn.commit()
                    conn.close()
                    st.session_state.prediction_result = {"prediction": lbl, "confidence": round(conf*100, 2), "alert_triggered": bool(alert)}
                st.rerun()

    if st.session_state.prediction_result:
        res = st.session_state.prediction_result
        label = res["prediction"]
        conf = res["confidence"]

        md("<div style='height:1.4rem'></div>")
        head_col, pdf_col = st.columns([3, 1])
        with head_col:
            st.subheader("Your results")
        if res.get("alert_triggered"):
            st.error("Your last two check-ins both showed high stress. We've flagged your profile so a campus counselor can reach out.")

        inp = st.session_state.survey_inputs
        psych_score = round((inp.get("anxiety", 0) + inp.get("depression", 0) + inp.get("exam_panic", 0)) / 3, 1)
        phys_score = round((inp.get("sleep_deprivation", 0) + inp.get("physical_exhaustion", 0) + inp.get("headache_frequency", 0)) / 3, 1)
        acad_score = round((inp.get("academic_workload", 0) + inp.get("peer_competition_pressure", 0)) / 2, 1)
        env_score = round((inp.get("poor_living_condition", 0) + inp.get("lack_of_social_support", 0) + inp.get("financial_hardship", 0) + inp.get("future_career_worry", 0)) / 4, 1)

        dims_dict = {
            "Psychological": psych_score,
            "Physical & Sleep": phys_score,
            "Academic": acad_score,
            "Environment": env_score
        }

        shap_drivers = compute_shap_drivers(inp)

        with pdf_col:
            pdf_bytes = generate_pdf_report(user["full_name"], label, conf, dims_dict, shap_drivers)
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"MindCare_Report_{user['username']}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        r1, r2 = st.columns([1, 1.6], gap="medium")
        with r1:
            md(gauge(label, conf))
        with r2:
            md('<div class="dims"><h4>Where it\'s coming from</h4>'
               + dim_bar("Psychological", psych_score)
               + dim_bar("Physical & sleep", phys_score)
               + dim_bar("Academic", acad_score)
               + dim_bar("Environment", env_score)
               + '</div>')

        shap_html = '<div class="shap-card"><h4 style="margin:0 0 .3rem">Why this result? (Explainable AI · SHAP)</h4><p style="color:var(--muted);font-size:.86rem;margin:0 0 .8rem">Top answers pushing your predicted stress level up or down:</p>'
        for d in shap_drivers:
            is_up = d["impact"] > 0
            pill_cls = "shap-up" if is_up else "shap-down"
            pill_txt = f"▲ Raised stress ({d['impact']:+.2f})" if is_up else f"▼ Lowered stress ({d['impact']:+.2f})"
            shap_html += f'<div class="shap-row"><span><b>{esc(d["label"])}</b> (your rating: {d["value"]}/5)</span><span class="shap-pill {pill_cls}">{pill_txt}</span></div>'
        shap_html += '</div>'
        md(shap_html)

        md("<div style='height:1.1rem'></div>")
        with st.container(border=True):
            st.markdown("#### 🎛️ What-if simulator")
            st.caption("Adjust key habits below to see how your predicted stress would shift in real time.")
            sim_c1, sim_c2, sim_c3 = st.columns(3)
            with sim_c1:
                sim_sleep = st.slider("Sleep disruptions (0=Never, 5=Daily)", 0, 5, int(inp.get("sleep_deprivation", 1)), key="sim_slp")
            with sim_c2:
                sim_exam = st.slider("Exam panic (0=None, 5=Extreme)", 0, 5, int(inp.get("exam_panic", 1)), key="sim_ex")
            with sim_c3:
                sim_work = st.slider("Academic workload (0=Light, 5=Crushing)", 0, 5, int(inp.get("academic_workload", 2)), key="sim_wk")

            sim_inputs = dict(inp)
            sim_inputs["sleep_deprivation"] = sim_sleep
            sim_inputs["exam_panic"] = sim_exam
            sim_inputs["academic_workload"] = sim_work

            ordered = list(local_meta["features"].keys())
            sim_df = pd.DataFrame([[sim_inputs.get(f, 1) for f in ordered]], columns=ordered)
            sim_idx = int(local_model.predict(sim_df)[0])
            sim_conf = round(float(local_model.predict_proba(sim_df).max()) * 100, 1)
            sim_label = local_meta["classes"][sim_idx]

            sim_col_color = "#2FA36B" if sim_label == "Low" else ("#E8A317" if sim_label == "Moderate" else "#E5484D")
            md(f'<div style="background:var(--bg);border-radius:12px;padding:.75rem 1rem;margin-top:.5rem;font-size:.95rem;">'
               f'Simulated outcome: <b style="color:{sim_col_color}">{sim_label} stress</b> ({sim_conf}% confidence)</div>')

        if label == "High":
            md("""
            <div class="crisis-box">
                <h4>🇮🇳 Immediate, Free & Confidential Support (India)</h4>
                <p>You don't have to carry this alone. Reach out to <b>Tele-MANAS</b> (24/7 Government of India mental health service) by dialing <b>14416</b> or <b>1-800-891-4416</b> — free, confidential, and available in English, Hindi, and regional languages.</p>
            </div>
            """)

        md("""
        <div class="breath-wrap">
            <div class="breath-circle">BREATHE</div>
            <div>
                <h4 style="margin:0 0 .25rem;font-size:1rem;">1-Minute Reset: Box Breathing (4-4-4-4)</h4>
                <p style="color:var(--muted);font-size:.88rem;margin:0;line-height:1.5;">
                    Follow the circle for 4 cycles: <b>Inhale</b> as it expands (4s) · <b>Hold</b> (4s) · <b>Exhale</b> as it shrinks (4s) · <b>Hold</b> (4s).
                </p>
            </div>
        </div>
        """)

        md("<div style='height:1.1rem'></div>")
        st.subheader("What may help")
        if phys_score >= 2.5:
            tip("🩺", "Sleep and body recovery", [
                "Keep a fixed 7–8 hour sleep window and put screens away 45 minutes before bed.",
                "Drink water through the day to ease tension headaches."])
        if acad_score >= 2.5:
            tip("📚", "Coursework and time", [
                "Study in 25-minute blocks with 5-minute breaks.",
                "Measure progress against your own milestones, not peer rankings."])
        if psych_score >= 2.5:
            tip("🧠", "Emotional wellbeing", [
                "Book a confidential session with campus counseling.",
                "Set aside 20 minutes a day with no phone or study."])
        if phys_score < 2.5 and acad_score < 2.5 and psych_score < 2.5:
            tip("🌱", "Keep your routine", [
                "Everything looks balanced. Keep your current study and sleep habits."])


with tab_traj:
    st.subheader("Your stress over time")
    if api_online:
        hist = requests.get(f"{API_URL}/history/{user['username']}").json().get("records", [])
    else:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("SELECT id, timestamp, predicted_stress, confidence, alert_triggered FROM predictions WHERE student_id=? ORDER BY id ASC", (user["username"],)).fetchall()
        conn.close()
        s_map = {"Low": 1, "Moderate": 2, "High": 3}
        hist = [
            {
                "sno": idx,
                "id": r[0],
                "timestamp": r[1],
                "stress": r[2],
                "stress_numeric": s_map.get(r[2], 1),
                "confidence": round(r[3]*100, 2),
                "alert_triggered": bool(r[4])
            }
            for idx, r in enumerate(rows, start=1)
        ]

    if hist:
        df_h = pd.DataFrame(hist)
        st.line_chart(df_h.set_index("timestamp")["stress_numeric"], color="#0E7C7B")
        st.caption("1 = Low · 2 = Moderate · 3 = High")

        st.divider()
        st.markdown("**Check-in history**")
        display_df = df_h[["sno", "timestamp", "stress", "confidence", "alert_triggered"]].rename(
            columns={
                "sno": "S.No.",
                "timestamp": "Timestamp (IST)",
                "stress": "Stress Level",
                "confidence": "Confidence (%)",
                "alert_triggered": "Escalation Alert"
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No check-ins yet. Complete your first one and your trend will show up here.")