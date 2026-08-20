import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ── PAGE CONFIG ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PV Microgrid Fault Detection System",
    page_icon="⚡",
    layout="wide"
)

# ── PATHS ─────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PROC = os.path.join(ROOT, 'scaler')
RES  = os.path.join(ROOT, 'models')

# ── LOAD MODELS ───────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf      = joblib.load(os.path.join(RES,  'rf_model.pkl'))
    scaler  = joblib.load(os.path.join(PROC, 'scaler.pkl'))
    classes_raw = open(os.path.join(PROC, 'class_names.csv')).read().splitlines()
    classes = [c for c in classes_raw if not c.strip().isdigit()]
    return rf, scaler, classes

rf_model, scaler, CLASS_NAMES = load_models()

# ── STRATEGY DESCRIPTIONS ─────────────────────────────────────────────────
STRATEGIES = {
    'Grid_Anomaly':   ('Island Mode',       'No grid import. Rely on battery and PV only.',       '🔴'),
    'Inverter_Fault': ('Grid-Priority Mode', 'Limit battery use. Import from grid safely.',        '🟠'),
    'Normal':         ('Optimal Mode',       'Aggressive battery use. Minimize grid import.',      '🟢'),
    'PV_Array_Fault': ('Conservative Mode',  'Reduce PV reliance. Increase grid tolerance.',       '🟡'),
    'Sensor_Fault':   ('Safe Mode',          'Minimal battery actions until fault is resolved.',   '🟣'),
}

FAULT_DESCRIPTIONS = {
    'Grid_Anomaly':   'Abnormal grid voltage or frequency detected. Grid is unstable.',
    'Inverter_Fault': 'Inverter operating outside normal parameters. Check switching circuit.',
    'Normal':         'System operating normally. No faults detected.',
    'PV_Array_Fault': 'PV array output degraded. Check for shading, soiling, or cell damage.',
    'Sensor_Fault':   'Sensor readings inconsistent. Verify measurement equipment.',
}

# ── HEADER ────────────────────────────────────────────────────────────────
st.title("⚡ PV Microgrid Fault Detection & Energy Optimization")
st.markdown("**Real-time fault classification and battery management recommendations**")
st.markdown("*Based on GPVS-Faults real laboratory dataset — University of Ilorin*")
st.divider()

# ── SIDEBAR ───────────────────────────────────────────────────────────────
st.sidebar.header("📥 Enter Sensor Readings")
st.sidebar.markdown("Input current PV system measurements:")

Ipv = st.sidebar.number_input("Ipv — PV Current (A)",        value=1.5,   step=0.01, format="%.4f")
Vpv = st.sidebar.number_input("Vpv — PV Voltage (V)",        value=101.3, step=0.1,  format="%.4f")
Vdc = st.sidebar.number_input("Vdc — DC Bus Voltage (V)",    value=143.8, step=0.1,  format="%.4f")
ia  = st.sidebar.number_input("ia  — Phase A Current (A)",   value=-0.13, step=0.01, format="%.4f")
ib  = st.sidebar.number_input("ib  — Phase B Current (A)",   value=0.49,  step=0.01, format="%.4f")
ic  = st.sidebar.number_input("ic  — Phase C Current (A)",   value=-0.35, step=0.01, format="%.4f")
va  = st.sidebar.number_input("va  — Phase A Voltage (V)",   value=41.7,  step=0.1,  format="%.4f")
vb  = st.sidebar.number_input("vb  — Phase B Voltage (V)",   value=-149.8,step=0.1,  format="%.4f")
vc  = st.sidebar.number_input("vc  — Phase C Voltage (V)",   value=109.0, step=0.1,  format="%.4f")

st.sidebar.divider()
predict_btn = st.sidebar.button("🔍 Classify Fault", type="primary", use_container_width=True)

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────
def build_features(Ipv, Vpv, Vdc, ia, ib, ic, va, vb, vc):
    PV_Power    = Ipv * Vpv
    I_imbalance = np.std([ia, ib, ic])
    V_imbalance = np.std([va, vb, vc])
    return np.array([[Ipv, Vpv, Vdc, ia, ib, ic, va, vb, vc,
                      PV_Power, I_imbalance, V_imbalance]])

# ── MAIN PANEL ────────────────────────────────────────────────────────────
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("📊 System Status")

    if predict_btn:
        features = build_features(Ipv, Vpv, Vdc, ia, ib, ic, va, vb, vc)
        features_scaled = scaler.transform(features)
        
        # Predict fault and probability
        fault_id   = rf_model.predict(features_scaled)[0]
        fault_proba = rf_model.predict_proba(features_scaled)[0]
        
        # Map fault ID to name
        if fault_id < len(CLASS_NAMES):
            fault_name = CLASS_NAMES[fault_id]
        else:
            fault_name = 'Normal'

        emoji, strategy_name, strategy_desc, dot = (
            STRATEGIES[fault_name][2],
            STRATEGIES[fault_name][0],
            STRATEGIES[fault_name][1],
            STRATEGIES[fault_name][2]
        )

        # Fault result box
        if fault_name == 'Normal':
            st.success(f"## {emoji} {fault_name.replace('_', ' ')}")
        elif fault_name in ['Grid_Anomaly', 'Inverter_Fault']:
            st.error(f"## {emoji} {fault_name.replace('_', ' ')}")
        else:
            st.warning(f"## {emoji} {fault_name.replace('_', ' ')}")

        st.markdown(f"**Description:** {FAULT_DESCRIPTIONS[fault_name]}")
        st.divider()

        # Confidence scores
        st.markdown("**Classification Confidence:**")
        for i, (cname, prob) in enumerate(zip(CLASS_NAMES, fault_proba)):
            bar_color = "🟦" if i == fault_id else "⬜"
            st.markdown(f"{bar_color} `{cname:<20}` {prob*100:5.1f}%")
            st.progress(float(prob))

        st.divider()

        # Energy recommendation
        st.subheader("🔋 Battery Management Recommendation")
        st.info(f"**Strategy: {strategy_name}**\n\n{strategy_desc}")

        # Derived values
        PV_Power    = Ipv * Vpv
        I_imbalance = np.std([ia, ib, ic])
        V_imbalance = np.std([va, vb, vc])

        m1, m2, m3 = st.columns(3)
        m1.metric("PV Power Output", f"{PV_Power:.2f} W")
        m2.metric("Current Imbalance", f"{I_imbalance:.4f} A")
        m3.metric("Voltage Imbalance", f"{V_imbalance:.2f} V")

    else:
        st.info("👈 Enter sensor readings in the sidebar and click **Classify Fault** to begin.")
        st.markdown("""
        **This system detects:**
        - ✅ Normal operation
        - ⚠️ PV Array Faults (shading, soiling, cell damage)
        - ⚠️ Inverter Faults (switching failures)
        - 🔴 Grid Anomalies (voltage/frequency instability)
        - 🟣 Sensor Faults (measurement errors)
        """)

with col2:
    st.subheader("📈 Model Performance Summary")

    perf_data = {
        'Model':         ['Random Forest', 'XGBoost', 'Decision Tree'],
        'Accuracy (%)':  [91.97, 90.30, 82.16],
        'Precision (%)': [92.12, 90.49, 83.39],
        'Recall (%)':    [91.97, 90.30, 82.16],
        'F1 Score (%)':  [92.00, 90.33, 82.16],
    }
    df_perf = pd.DataFrame(perf_data)
    st.dataframe(df_perf, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("⚡ Energy Optimization Results")

    opt_data = {
        'Strategy':           ['Fault-Unaware', 'Fault-Aware (Proposed)'],
        'Grid Import':        [182.93, 129.42],
        'Grid Reduction (%)': ['-', '29.3%'],
        'Cost Reduction (%)': ['-', '29.3%'],
    }
    df_opt = pd.DataFrame(opt_data)
    st.dataframe(df_opt, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("🔬 Dataset Information")
    st.markdown("""
    | Property | Value |
    |----------|-------|
    | Source | GPVS-Faults (Mendeley Data) |
    | Total Samples | 50,000 |
    | Fault Types | 5 |
    | Features | 12 |
    | Train/Test Split | 80/20 |
    | Cross-Validation | 5-Fold |
    """)

# ── FOOTER ────────────────────────────────────────────────────────────────
st.divider()
st.caption("Data-Driven Fault Detection and Energy Optimization in PV-Integrated Microgrids | "
           "Department of Telecommunications Science, University of Ilorin | "
           "Real data: Bakdi et al. (2020), Mendeley Data")
