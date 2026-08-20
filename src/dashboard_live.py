import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
from collections import deque

# ── PAGE CONFIG ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PV Microgrid — Live Monitoring",
    page_icon="⚡",
    layout="wide"
)

# ── PATHS ─────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PROC = os.path.join(ROOT, 'scaler')
RES  = os.path.join(ROOT, 'models')
RAW  = os.path.join(ROOT, 'data', 'raw')

# ── LOAD MODELS ───────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf     = joblib.load(os.path.join(RES,  'rf_model.pkl'))
    scaler = joblib.load(os.path.join(PROC, 'scaler.pkl'))
    raw    = open(os.path.join(PROC, 'class_names.csv')).read().splitlines()
    classes = [c for c in raw if not c.strip().isdigit()]
    return rf, scaler, classes

@st.cache_data
def load_live_data():
    """Load real sensor data from GPVS dataset for streaming simulation."""
    frames = []
    file_labels = {
        'F0L': 'Normal',        'F0M': 'Normal',
        'F1L': 'PV_Array_Fault','F1M': 'PV_Array_Fault',
        'F2L': 'Inverter_Fault','F2M': 'Inverter_Fault',
        'F3L': 'Grid_Anomaly',  'F3M': 'Grid_Anomaly',
        'F4L': 'Sensor_Fault',  'F4M': 'Sensor_Fault',
    }
    for fname, label in file_labels.items():
        fpath = os.path.join(RAW, fname + '.csv')
        if os.path.exists(fpath):
            df = pd.read_csv(fpath).head(300)
            df['true_fault'] = label
            frames.append(df)
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
        return combined
    return None

rf_model, scaler, CLASS_NAMES = load_models()
live_data = load_live_data()

# ── CONSTANTS ─────────────────────────────────────────────────────────────
FAULT_EMOJI = {
    'Normal':         '🟢',
    'PV_Array_Fault': '🟡',
    'Inverter_Fault': '🟠',
    'Grid_Anomaly':   '🔴',
    'Sensor_Fault':   '🟣',
}

STRATEGIES = {
    'Normal':         'Optimal Mode — Aggressive battery use, minimize grid import',
    'PV_Array_Fault': 'Conservative Mode — Reduce PV reliance, increase grid tolerance',
    'Inverter_Fault': 'Grid-Priority Mode — Limit battery, import from grid safely',
    'Grid_Anomaly':   'Island Mode — No grid import, rely on battery and PV only',
    'Sensor_Fault':   'Safe Mode — Minimal actions until fault is resolved',
}

FEATURE_COLS = ['Ipv','Vpv','Vdc','ia','ib','ic','va','vb','vc']

def build_features(row):
    vals = [row.get(c, 0.0) for c in FEATURE_COLS]
    Ipv, Vpv = vals[0], vals[1]
    ia, ib, ic = vals[3], vals[4], vals[5]
    va, vb, vc = vals[6], vals[7], vals[8]
    PV_Power    = Ipv * Vpv
    I_imbalance = np.std([ia, ib, ic])
    V_imbalance = np.std([va, vb, vc])
    return np.array(vals + [PV_Power, I_imbalance, V_imbalance]).reshape(1, -1)

def classify_reading(row):
    features = build_features(row)
    features_scaled = scaler.transform(features)
    fault_id   = rf_model.predict(features_scaled)[0]
    fault_proba = rf_model.predict_proba(features_scaled)[0]
    fault_name = CLASS_NAMES[fault_id] if fault_id < len(CLASS_NAMES) else 'Normal'
    confidence = fault_proba[fault_id] * 100
    return fault_name, confidence, fault_proba

# ── SESSION STATE ─────────────────────────────────────────────────────────
if 'running'       not in st.session_state: st.session_state.running       = False
if 'row_index'     not in st.session_state: st.session_state.row_index     = 0
if 'history'       not in st.session_state: st.session_state.history       = []
if 'fault_counts'  not in st.session_state: st.session_state.fault_counts  = {c:0 for c in CLASS_NAMES}
if 'total_read'    not in st.session_state: st.session_state.total_read    = 0
if 'correct_count' not in st.session_state: st.session_state.correct_count = 0

# ── HEADER ────────────────────────────────────────────────────────────────
st.title("⚡ PV Microgrid — Live Fault Monitoring System")
st.caption("Real-time fault detection using GPVS-Faults dataset | "
           "Random Forest classifier | University of Ilorin")
st.divider()

# ── CONTROL PANEL ─────────────────────────────────────────────────────────
ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)

with ctrl1:
    delay = st.number_input("Interval (seconds)", 
                             min_value=0.5, max_value=60.0, 
                             value=3.0, step=0.5,
                             help="How long each reading stays on screen")

with ctrl2:
    if st.button("▶ Start Monitoring", type="primary", use_container_width=True):
        st.session_state.running = True

with ctrl3:
    if st.button("⏹ Stop", use_container_width=True):
        st.session_state.running = False

with ctrl4:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.running      = False
        st.session_state.row_index    = 0
        st.session_state.history      = []
        st.session_state.fault_counts = {c:0 for c in CLASS_NAMES}
        st.session_state.total_read   = 0
        st.session_state.correct_count= 0
        st.rerun()

st.divider()

# ── MAIN DISPLAY ──────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.3, 1])

with col_left:
    # Current reading display
    status_placeholder  = st.empty()
    metrics_placeholder = st.empty()
    history_placeholder = st.empty()

with col_right:
    st.subheader("📊 Fault Detection Statistics")
    stats_placeholder = st.empty()
    chart_placeholder = st.empty()

# ── LIVE MONITORING LOOP ──────────────────────────────────────────────────
if st.session_state.running and live_data is not None:

    idx = st.session_state.row_index % len(live_data)
    row = live_data.iloc[idx]

    # Classify current reading
    fault_name, confidence, proba = classify_reading(row)
    true_fault = row.get('true_fault', 'Unknown')
    pv_power   = row.get('Ipv', 0) * row.get('Vpv', 0)
    emoji      = FAULT_EMOJI.get(fault_name, '⚪')
    timestamp  = datetime.now().strftime("%H:%M:%S")

    # Update history
    st.session_state.history.append({
        'time':       timestamp,
        'fault':      fault_name,
        'confidence': confidence,
        'true_fault': true_fault,
        'pv_power':   pv_power,
        'correct':    fault_name == true_fault,
    })
    if len(st.session_state.history) > 50:
        st.session_state.history.pop(0)

    # Update counts
    if fault_name in st.session_state.fault_counts:
        st.session_state.fault_counts[fault_name] += 1
    st.session_state.total_read    += 1
    st.session_state.correct_count += int(fault_name == true_fault)
    st.session_state.row_index     += 1

    # ── LEFT PANEL ────────────────────────────────────────────────────────
    with status_placeholder.container():
        st.subheader("📡 Current Reading")
        if fault_name == 'Normal':
            st.success(f"## {emoji} {fault_name.replace('_',' ')}  —  {confidence:.1f}% confidence")
        elif fault_name == 'Grid_Anomaly':
            st.error(f"## {emoji} {fault_name.replace('_',' ')}  —  {confidence:.1f}% confidence")
        else:
            st.warning(f"## {emoji} {fault_name.replace('_',' ')}  —  {confidence:.1f}% confidence")

        st.markdown(f"**🔋 Recommended Action:** {STRATEGIES[fault_name]}")
        st.caption(f"Timestamp: {timestamp} | "
                   f"True label: {true_fault} | "
                   f"{'✅ Correct' if fault_name == true_fault else '❌ Incorrect'}")

    with metrics_placeholder.container():
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PV Power",    f"{pv_power:.1f} W")
        m2.metric("Ipv",         f"{row.get('Ipv',0):.3f} A")
        m3.metric("Vpv",         f"{row.get('Vpv',0):.2f} V")
        m4.metric("Vdc",         f"{row.get('Vdc',0):.2f} V")

    # History table
    with history_placeholder.container():
        st.subheader("📋 Recent Readings")
        if st.session_state.history:
            hist_df = pd.DataFrame(st.session_state.history[-10:][::-1])
            hist_df['fault']      = hist_df['fault'].str.replace('_',' ')
            hist_df['true_fault'] = hist_df['true_fault'].str.replace('_',' ')
            hist_df['confidence'] = hist_df['confidence'].round(1).astype(str) + '%'
            hist_df['correct']    = hist_df['correct'].map({True:'✅', False:'❌'})
            hist_df = hist_df[['time','fault','confidence','true_fault','correct','pv_power']]
            hist_df.columns = ['Time','Detected','Confidence','True Label','Match','PV Power']
            st.dataframe(hist_df, hide_index=True, use_container_width=True)

    # ── RIGHT PANEL ───────────────────────────────────────────────────────
    with stats_placeholder.container():
        total = st.session_state.total_read
        acc   = (st.session_state.correct_count / total * 100) if total > 0 else 0
        s1, s2 = st.columns(2)
        s1.metric("Total Readings", total)
        s2.metric("Live Accuracy",  f"{acc:.1f}%")

    with chart_placeholder.container():
        counts = st.session_state.fault_counts
        if sum(counts.values()) > 0:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            names  = [n.replace('_','\n') for n in counts.keys()]
            values = list(counts.values())
            colors = ['#2ecc71','#f1c40f','#e67e22','#e74c3c','#9b59b6']
            bars = ax.bar(names, values, color=colors, edgecolor='white', lw=0.5)
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x()+bar.get_width()/2,
                            bar.get_height()+0.3,
                            str(val), ha='center', fontsize=9, fontweight='bold')
            ax.set_ylabel('Count', fontsize=10)
            ax.set_title('Fault Detection Counts', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # Auto-refresh
    time.sleep(delay)
    st.rerun()

elif live_data is None:
    st.error("❌ Raw data not found. Make sure CSV files are in data/raw/ folder.")

else:
    # Not running — show welcome state
    with status_placeholder.container():
        st.subheader("📡 Current Reading")
        st.info("Click **▶ Start Monitoring** to begin live fault detection.")

    with stats_placeholder.container():
        if st.session_state.total_read > 0:
            total = st.session_state.total_read
            acc   = st.session_state.correct_count / total * 100
            s1, s2 = st.columns(2)
            s1.metric("Total Readings", total)
            s2.metric("Final Accuracy", f"{acc:.1f}%")
        else:
            st.info("Statistics will appear here during monitoring.")

# ── FOOTER ────────────────────────────────────────────────────────────────
st.divider()
st.caption("⚡ Data-Driven Fault Detection and Energy Optimization in PV-Integrated Microgrids | "
           "Real data: Bakdi et al. (2020), GPVS-Faults Dataset, Mendeley Data | "
           "Department of Telecommunications Science, University of Ilorin")
