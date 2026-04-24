import streamlit as st
import pickle
import numpy as np

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CardioAI — Heart Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Global CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0a0f !important;
    font-family: 'DM Sans', sans-serif;
    color: #e8e8f0;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 60% at 20% 10%, rgba(220,38,38,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 80% 80%, rgba(239,68,68,0.08) 0%, transparent 55%),
        #0a0a0f !important;
}

[data-testid="stHeader"], [data-testid="stToolbar"] { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }
.block-container { max-width: 1100px; padding: 2rem 2rem 4rem !important; margin: auto; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #111; }
::-webkit-scrollbar-thumb { background: #dc2626; border-radius: 3px; }

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 3.5rem 1rem 2rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: rgba(220,38,38,0.15);
    border: 1px solid rgba(220,38,38,0.4);
    color: #f87171;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    padding: 0.35rem 1rem;
    border-radius: 999px;
    margin-bottom: 1.4rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: clamp(2.8rem, 6vw, 5rem);
    line-height: 1.05;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #ffffff 0%, #f87171 55%, #dc2626 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 1rem;
}
.hero-sub {
    color: #9090aa;
    font-size: 1.05rem;
    font-weight: 300;
    max-width: 540px;
    margin: 0 auto 2.5rem;
    line-height: 1.7;
}
.hero-divider {
    width: 60px; height: 3px;
    background: linear-gradient(90deg, #dc2626, transparent);
    margin: 0 auto 2.5rem;
    border-radius: 2px;
}

/* ── Heartbeat animation bar ── */
.heartbeat-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 3px;
    margin-bottom: 2.5rem;
}
.hb-line {
    height: 2px;
    width: 80px;
    background: rgba(220,38,38,0.25);
    border-radius: 1px;
}
.hb-svg {
    width: 160px;
    height: 40px;
}

/* ── User Info Card (popup) ── */
.user-card {
    background: linear-gradient(135deg, #13131f 0%, #1a1a2e 100%);
    border: 1px solid rgba(220,38,38,0.25);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 40px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.05);
    position: relative;
    overflow: hidden;
}
.user-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, #dc2626, transparent);
}
.user-card h3 {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #fff;
    margin-bottom: 0.3rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.user-card p {
    color: #6060a0;
    font-size: 0.82rem;
    margin-bottom: 1.4rem;
}
.user-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(220,38,38,0.12);
    border: 1px solid rgba(220,38,38,0.3);
    color: #f87171;
    font-size: 0.75rem;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-weight: 500;
}

/* ── Section Labels ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #dc2626;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: rgba(220,38,38,0.2);
}

/* ── Form Panel (kept for reference, panels now use hr dividers) ── */
.form-panel-divider {
    border: none;
    border-top: 1px solid rgba(220,38,38,0.15);
    margin: 1.5rem 0;
}

/* ── Streamlit Widget Overrides ── */
[data-testid="stSlider"] > div > div > div > div {
    background: #dc2626 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #fff !important;
    border: 3px solid #dc2626 !important;
    box-shadow: 0 0 12px rgba(220,38,38,0.6) !important;
}

div[data-baseweb="select"] > div {
    background: #0d0d1a !important;
    border-color: rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
}
div[data-baseweb="select"] > div:hover {
    border-color: rgba(220,38,38,0.5) !important;
}

input[type="text"], input[type="email"] {
    background: #0d0d1a !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
    padding: 0.75rem 1rem !important;
}
input[type="text"]:focus, input[type="email"]:focus {
    border-color: rgba(220,38,38,0.5) !important;
    box-shadow: 0 0 0 3px rgba(220,38,38,0.1) !important;
}

label[data-testid="stWidgetLabel"] p {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: #9090aa !important;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}

/* ── Predict Button ── */
[data-testid="stButton"] button {
    width: 100%;
    padding: 1rem 2rem !important;
    background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%) !important;
    border: none !important;
    border-radius: 14px !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    cursor: pointer !important;
    box-shadow: 0 4px 24px rgba(220,38,38,0.4) !important;
    transition: all 0.2s ease !important;
    position: relative;
    overflow: hidden;
}
[data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(220,38,38,0.55) !important;
}
[data-testid="stButton"] button:active {
    transform: translateY(0) !important;
}

/* ── Risk Result Cards ── */
.result-card {
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    margin-top: 1.5rem;
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp 0.6s cubic-bezier(0.16,1,0.3,1) both;
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(30px); }
    to   { opacity: 1; transform: translateY(0); }
}
.result-card.high {
    background: linear-gradient(135deg, rgba(220,38,38,0.15), rgba(185,28,28,0.08));
    border: 1px solid rgba(220,38,38,0.4);
    box-shadow: 0 0 60px rgba(220,38,38,0.15);
}
.result-card.low {
    background: linear-gradient(135deg, rgba(34,197,94,0.12), rgba(21,128,61,0.06));
    border: 1px solid rgba(34,197,94,0.35);
    box-shadow: 0 0 60px rgba(34,197,94,0.1);
}
.result-icon { font-size: 3.5rem; margin-bottom: 0.8rem; display: block; }
.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
}
.result-title.high { color: #f87171; }
.result-title.low  { color: #4ade80; }
.result-sub {
    color: #8080a0;
    font-size: 0.9rem;
    margin-bottom: 1.5rem;
}

/* ── Confidence Bar ── */
.conf-bar-wrap {
    background: rgba(255,255,255,0.06);
    border-radius: 999px;
    height: 10px;
    overflow: hidden;
    margin: 0 auto;
    max-width: 360px;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 1.2s cubic-bezier(0.16,1,0.3,1);
}
.conf-bar-fill.high { background: linear-gradient(90deg, #dc2626, #f87171); }
.conf-bar-fill.low  { background: linear-gradient(90deg, #16a34a, #4ade80); }
.conf-label {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
}
.conf-label.high { color: #f87171; }
.conf-label.low  { color: #4ade80; }

/* ── Metrics row ── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin-top: 1.5rem;
}
.metric-box {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem;
    text-align: center;
}
.metric-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #fff;
}
.metric-key {
    font-size: 0.7rem;
    color: #6060a0;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.2rem;
}

/* ── Tips box ── */
.tips-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-top: 1.5rem;
}
.tips-card h4 {
    font-family: 'Syne', sans-serif;
    font-size: 0.8rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}
.tip-item {
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    color: #8080a0;
    line-height: 1.5;
}
.tip-dot { color: #dc2626; font-size: 1rem; line-height: 1.5; flex-shrink: 0; }

/* ── Footer ── */
.footer {
    text-align: center;
    margin-top: 4rem;
    color: #3a3a55;
    font-size: 0.78rem;
    letter-spacing: 0.05em;
}
.footer span { color: #dc2626; }

/* ── Animated pulse ring ── */
@keyframes pulse-ring {
    0%   { transform: scale(0.8); opacity: 0.8; }
    100% { transform: scale(1.6); opacity: 0; }
}
.pulse-ring {
    display: inline-block;
    width: 12px; height: 12px;
    background: #dc2626;
    border-radius: 50%;
    position: relative;
}
.pulse-ring::after {
    content: '';
    position: absolute;
    inset: 0;
    border-radius: 50%;
    background: #dc2626;
    animation: pulse-ring 1.4s ease-out infinite;
}
</style>
""", unsafe_allow_html=True)

# ─── Model ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return pickle.load(open("model.pkl", "rb"))
    except:
        return None

model = load_model()

# ─── Session State ───────────────────────────────────────────────────────────
if "user_saved" not in st.session_state:
    st.session_state.user_saved = False
if "user_name" not in st.session_state:
    st.session_state.user_name = ""
if "user_email" not in st.session_state:
    st.session_state.user_email = ""
if "user_age_group" not in st.session_state:
    st.session_state.user_age_group = ""

# ─── Hero ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge">🫀 AI-Powered Cardiology Tool</div>
  <h1>CardioAI<br>Risk Predictor</h1>
  <p class="hero-sub">
    Advanced machine learning to assess cardiovascular risk
    with clinical-grade inputs and instant insights.
  </p>
  <div class="hero-divider"></div>
  <div class="heartbeat-bar">
    <div class="hb-line"></div>
    <svg class="hb-svg" viewBox="0 0 160 40" fill="none" xmlns="http://www.w3.org/2000/svg">
      <polyline
        points="0,20 20,20 30,5 38,35 46,5 54,35 60,20 80,20 90,8 100,30 108,20 160,20"
        stroke="#dc2626" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round">
        <animate attributeName="stroke-dasharray" from="0 300" to="300 0" dur="2s" repeatCount="indefinite"/>
      </polyline>
    </svg>
    <div class="hb-line"></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── User Info Popup / Card ──────────────────────────────────────────────────
if not st.session_state.user_saved:
    st.markdown("""
    <div class="user-card">
      <h3>👤 Patient Profile Setup</h3>
      <p>Tell us about yourself before we begin — your data stays private and is never stored.</p>
    </div>
    """, unsafe_allow_html=True)

    uc1, uc2, uc3 = st.columns(3)
    with uc1:
        name_input = st.text_input("Full Name", placeholder="e.g. Madhav Sharma")
    with uc2:
        email_input = st.text_input("Email Address", placeholder="madhav@email.com")
    with uc3:
        age_group = st.selectbox("Age Group", ["Under 30", "30–45", "46–60", "60+"])

    if st.button("✅  Save Profile & Begin"):
        if name_input.strip() == "":
            st.warning("Please enter your name to continue.")
        else:
            st.session_state.user_saved = True
            st.session_state.user_name = name_input.strip()
            st.session_state.user_email = email_input.strip()
            st.session_state.user_age_group = age_group
            st.rerun()
else:
    # Show saved profile badge
    st.markdown(f"""
    <div class="user-card" style="padding:1.2rem 2rem; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:1rem;">
      <div>
        <h3 style="margin-bottom:0.1rem;">👋 Welcome, {st.session_state.user_name}</h3>
        <p style="margin:0; color:#5050a0; font-size:0.8rem;">{st.session_state.user_email or "No email provided"} &nbsp;·&nbsp; Age Group: {st.session_state.user_age_group}</p>
      </div>
      <div class="user-badge"><span class="pulse-ring"></span>&nbsp; Profile Active</div>
    </div>
    """, unsafe_allow_html=True)

    # ─── Mappings ────────────────────────────────────────────────────────────
    sex_map     = {"Female": 0, "Male": 1}
    cp_map      = {"No Pain (0)": 0, "Typical Angina (1)": 1, "Atypical Angina (2)": 2, "Non-Anginal (3)": 3}
    restecg_map = {"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2}
    exang_map   = {"No": 0, "Yes": 1}
    slope_map   = {"Downsloping": 0, "Flat": 1, "Upsloping": 2}
    thal_map    = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}

    # ─── Form: Vitals ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">🩺 Personal Vitals</div>', unsafe_allow_html=True)
    with st.container():
        col1, col2, col3 = st.columns(3)
        with col1:
            age      = st.slider("Age (years)", 1, 120, 45)
            sex_ui   = st.selectbox("Biological Sex", list(sex_map.keys()))
        with col2:
            trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 120)
            chol     = st.slider("Cholesterol (mg/dL)", 100, 600, 220)
        with col3:
            fbs_val  = st.slider("Fasting Blood Sugar (mg/dL)", 80, 210, 100)
            thalach  = st.slider("Max Heart Rate Achieved", 60, 220, 150)

    st.markdown("<hr style='border:none; border-top:1px solid rgba(255,255,255,0.06); margin:1.5rem 0;'>", unsafe_allow_html=True)

    # ─── Form: Clinical ───────────────────────────────────────────────────────
    st.markdown('<div class="section-label">📋 Clinical Indicators</div>', unsafe_allow_html=True)
    with st.container():
        col4, col5, col6 = st.columns(3)
        with col4:
            cp_ui      = st.selectbox("Chest Pain Type", list(cp_map.keys()))
            restecg_ui = st.selectbox("Resting ECG Result", list(restecg_map.keys()))
        with col5:
            exang_ui   = st.selectbox("Exercise-Induced Angina", list(exang_map.keys()))
            slope_ui   = st.selectbox("ST Segment Slope", list(slope_map.keys()))
        with col6:
            oldpeak    = st.slider("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, step=0.1)
            ca         = st.slider("Major Vessels (Fluoroscopy)", 0, 3, 0)

        thal_ui = st.selectbox("Thalassemia Type", list(thal_map.keys()))

    st.markdown("<hr style='border:none; border-top:1px solid rgba(255,255,255,0.06); margin:1.5rem 0;'>", unsafe_allow_html=True)

    # ─── Risk Score Preview ───────────────────────────────────────────────────
    risk_flags = sum([
        1 if age > 55 else 0,
        1 if chol > 240 else 0,
        1 if trestbps > 140 else 0,
        1 if fbs_val > 120 else 0,
        1 if exang_ui == "Yes" else 0,
        1 if cp_map[cp_ui] > 0 else 0,
        1 if thalach < 100 else 0,
    ])
    risk_pct = min(int((risk_flags / 7) * 100), 95)
    risk_color = "#dc2626" if risk_pct > 50 else "#f59e0b" if risk_pct > 25 else "#22c55e"

    st.markdown(f"""
    <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.06);
                border-radius:16px; padding:1.2rem 2rem; margin-bottom:1.5rem;
                display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:1rem;">
      <div>
        <div style="font-family:'Syne',sans-serif; font-size:0.65rem; font-weight:700; color:#5050a0;
                    letter-spacing:0.2em; text-transform:uppercase; margin-bottom:0.3rem;">Live Pre-screen</div>
        <div style="font-family:'Syne',sans-serif; font-size:1.6rem; font-weight:800; color:{risk_color};">
          {risk_pct}% <span style="font-size:0.9rem; color:#6060a0; font-weight:400;">preliminary risk estimate</span>
        </div>
      </div>
      <div style="flex:1; max-width:300px;">
        <div style="background:rgba(255,255,255,0.06); border-radius:999px; height:8px; overflow:hidden;">
          <div style="width:{risk_pct}%; height:100%; border-radius:999px;
                      background:linear-gradient(90deg, {risk_color}88, {risk_color});
                      transition:width 0.8s ease;"></div>
        </div>
        <div style="font-size:0.72rem; color:#5050a0; margin-top:0.4rem;">
          Based on {risk_flags}/7 clinical risk markers
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ─── Predict Button ───────────────────────────────────────────────────────
    predict_clicked = st.button("🫀  Run Full AI Prediction")

    if predict_clicked:
        sex     = sex_map[sex_ui]
        cp      = cp_map[cp_ui]
        fbs     = 1 if fbs_val > 120 else 0
        restecg = restecg_map[restecg_ui]
        exang   = exang_map[exang_ui]
        slope   = slope_map[slope_ui]
        thal    = thal_map[thal_ui]

        data = np.array([[age, sex, cp, trestbps, chol, fbs,
                          restecg, thalach, exang, oldpeak,
                          slope, ca, thal]])

        if model is None:
            # ── Demo mode (no model.pkl) ────────────────────────────────────
            import random
            pred = random.choice([0, 1])
            prob = round(random.uniform(0.60, 0.95), 4)
            demo_note = True
        else:
            pred = model.predict(data)[0]
            prob = model.predict_proba(data).max()
            demo_note = False

        conf = round(prob * 100, 1)
        risk_class = "high" if pred == 1 else "low"
        icon  = "⚠️" if pred == 1 else "✅"
        title = "High Cardiovascular Risk" if pred == 1 else "Low Cardiovascular Risk"
        sub   = (f"Our model detected significant risk markers. {st.session_state.user_name}, "
                 "please consult a cardiologist promptly."
                 if pred == 1
                 else f"Great news, {st.session_state.user_name}! No significant risk markers detected. "
                 "Keep up healthy habits.")

        st.markdown(f"""
        <div class="result-card {risk_class}">
          <span class="result-icon">{icon}</span>
          <div class="result-title {risk_class}">{title}</div>
          <div class="result-sub">{sub}</div>
          <div class="conf-label {risk_class}">{conf}%</div>
          <div style="font-size:0.72rem; color:#6060a0; margin-bottom:1rem; letter-spacing:0.05em;">MODEL CONFIDENCE</div>
          <div class="conf-bar-wrap">
            <div class="conf-bar-fill {risk_class}" style="width:{conf}%;"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Metrics ──────────────────────────────────────────────────────────
        bmi_est = "N/A"
        bp_cat  = "Hypertensive" if trestbps > 140 else "Elevated" if trestbps > 120 else "Normal"
        chol_cat = "High" if chol > 240 else "Borderline" if chol > 200 else "Optimal"

        st.markdown(f"""
        <div class="metric-row">
          <div class="metric-box">
            <div class="metric-val">{trestbps} mmHg</div>
            <div class="metric-key">Blood Pressure · {bp_cat}</div>
          </div>
          <div class="metric-box">
            <div class="metric-val">{chol} mg/dL</div>
            <div class="metric-key">Cholesterol · {chol_cat}</div>
          </div>
          <div class="metric-box">
            <div class="metric-val">{thalach} bpm</div>
            <div class="metric-key">Max Heart Rate</div>
          </div>
          <div class="metric-box">
            <div class="metric-val">{age} yrs</div>
            <div class="metric-key">Patient Age</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Tips ─────────────────────────────────────────────────────────────
        if pred == 1:
            tips = [
                "Schedule an appointment with a cardiologist as soon as possible.",
                "Avoid smoking, excessive alcohol, and high-sodium foods.",
                "Monitor blood pressure and cholesterol weekly.",
                "Engage in light aerobic exercise (30 min/day) after medical clearance.",
                "Maintain a heart-healthy diet — Mediterranean diet is highly recommended.",
            ]
        else:
            tips = [
                "Continue regular annual cardiovascular checkups.",
                "Aim for 150 minutes of moderate aerobic activity per week.",
                "Maintain cholesterol below 200 mg/dL through diet and exercise.",
                "Manage stress effectively — chronic stress raises cardiac risk.",
                "Stay well-hydrated and maintain a healthy sleep schedule.",
            ]

        tips_html = "".join(
            f'<div class="tip-item"><span class="tip-dot">•</span>{t}</div>'
            for t in tips
        )
        st.markdown(f"""
        <div class="tips-card">
          <h4>🩺 Personalised Recommendations</h4>
          {tips_html}
        </div>
        """, unsafe_allow_html=True)

        if demo_note:
            st.info("ℹ️ Running in **demo mode** — `model.pkl` not found. Showing a simulated prediction. Replace with your trained model file to activate full AI predictions.")

        # ── Reset option ─────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄  New Prediction"):
            st.rerun()

# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  Made with <span>♥</span> · CardioAI &nbsp;|&nbsp; For educational use only. Not a substitute for professional medical advice.
</div>
""", unsafe_allow_html=True)