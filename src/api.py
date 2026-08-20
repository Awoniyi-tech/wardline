"""
PV Microgrid Fault Detection API
=================================
Run with:  python api.py
Test with: python test_api.py

Endpoints:
  GET  /              - API info
  GET  /health        - Health check
  POST /predict       - Classify fault from sensor readings
  POST /predict/batch - Classify multiple readings at once
  GET  /model/info    - Model performance summary
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # allows the Wardline dashboard (or any browser client) to call this API

# ── PATHS ─────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)                    # project root (one level up from src/)
PROC = os.path.join(ROOT, 'scaler')             # scaler.pkl + class_names.csv live here
RES  = os.path.join(ROOT, 'models')             # trained model .pkl files live here
STATE_FILE = os.path.join(ROOT, 'state.json')   # written continuously by agent.py

# ── LOAD MODELS ───────────────────────────────────────────────────────────
print("Loading models...")
rf_model = joblib.load(os.path.join(RES,  'rf_model.pkl'))
scaler   = joblib.load(os.path.join(PROC, 'scaler.pkl'))
raw      = open(os.path.join(PROC, 'class_names.csv')).read().splitlines()
CLASS_NAMES = [c for c in raw if not c.strip().isdigit()]
print(f"Models loaded. Classes: {CLASS_NAMES}")

# ── STRATEGY MAPPING ──────────────────────────────────────────────────────
STRATEGIES = {
    'Normal':         {
        'mode':   'Optimal',
        'action': 'Aggressive battery use. Maximize solar utilisation. Minimize grid import.',
        'charge_rate': 1.0, 'discharge_rate': 1.0, 'grid_tolerance': 0.3
    },
    'PV Array Fault': {
        'mode':   'Conservative',
        'action': 'Reduce reliance on PV output. Increase grid tolerance.',
        'charge_rate': 0.5, 'discharge_rate': 0.8, 'grid_tolerance': 0.6
    },
    'Inverter Fault': {
        'mode':   'Grid-Priority',
        'action': 'Limit battery discharge. Import from grid. Check inverter.',
        'charge_rate': 0.2, 'discharge_rate': 0.3, 'grid_tolerance': 0.9
    },
    'Grid Anomaly':   {
        'mode':   'Island',
        'action': 'Disconnect from grid. Operate on battery and PV only.',
        'charge_rate': 0.9, 'discharge_rate': 1.0, 'grid_tolerance': 0.0
    },
    'Sensor Fault':   {
        'mode':   'Safe',
        'action': 'Minimal battery actions. Verify sensor readings before proceeding.',
        'charge_rate': 0.3, 'discharge_rate': 0.3, 'grid_tolerance': 0.5
    },
}

SEVERITY = {
    'Normal': 'OK', 'PV Array Fault': 'WARNING',
    'Inverter Fault': 'WARNING', 'Grid Anomaly': 'CRITICAL',
    'Sensor Fault': 'WARNING'
}

# ── FEATURE ENGINEERING ───────────────────────────────────────────────────
def build_features(data):
    """Build 12-feature vector from 9 raw sensor readings."""
    Ipv = float(data.get('Ipv', 0))
    Vpv = float(data.get('Vpv', 0))
    Vdc = float(data.get('Vdc', 0))
    ia  = float(data.get('ia',  0))
    ib  = float(data.get('ib',  0))
    ic  = float(data.get('ic',  0))
    va  = float(data.get('va',  0))
    vb  = float(data.get('vb',  0))
    vc  = float(data.get('vc',  0))

    PV_Power    = Ipv * Vpv
    I_imbalance = float(np.std([ia, ib, ic]))
    V_imbalance = float(np.std([va, vb, vc]))

    return np.array([[Ipv, Vpv, Vdc, ia, ib, ic, va, vb, vc,
                      PV_Power, I_imbalance, V_imbalance]])

def classify(data):
    """Run fault classification on one reading."""
    features        = build_features(data)
    features_scaled = scaler.transform(features)
    fault_id        = int(rf_model.predict(features_scaled)[0])
    proba           = rf_model.predict_proba(features_scaled)[0]
    fault_name      = CLASS_NAMES[fault_id] if fault_id < len(CLASS_NAMES) else 'Normal'
    confidence      = float(proba[fault_id]) * 100
    strategy        = STRATEGIES.get(fault_name, STRATEGIES['Normal'])

    return {
        'fault_detected':   fault_name,
        'severity':         SEVERITY.get(fault_name, 'OK'),
        'confidence_pct':   round(confidence, 2),
        'all_probabilities': {
            CLASS_NAMES[i]: round(float(p)*100, 2)
            for i, p in enumerate(proba)
            if i < len(CLASS_NAMES)
        },
        'recommended_strategy': {
            'mode':           strategy['mode'],
            'action':         strategy['action'],
            'charge_rate':    strategy['charge_rate'],
            'discharge_rate': strategy['discharge_rate'],
            'grid_tolerance': strategy['grid_tolerance'],
        },
        'derived_features': {
            'PV_Power_W':      round(float(data.get('Ipv',0)) * float(data.get('Vpv',0)), 4),
            'I_imbalance_A':   round(float(np.std([data.get('ia',0), data.get('ib',0), data.get('ic',0)])), 4),
            'V_imbalance_V':   round(float(np.std([data.get('va',0), data.get('vb',0), data.get('vc',0)])), 4),
        },
        'timestamp': datetime.utcnow().isoformat() + 'Z',
    }

# ── ROUTES ────────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'name':        'PV Microgrid Fault Detection API',
        'version':     '1.0',
        'description': 'Real-time fault detection and energy optimization for PV microgrids',
        'institution': 'University of Ilorin, Department of Telecommunications Science',
        'dataset':     'GPVS-Faults (Bakdi et al., 2020) — Mendeley Data',
        'model':       'Random Forest Classifier — 91.97% accuracy on 5 fault classes',
        'endpoints': {
            'GET  /':              'API information',
            'GET  /health':        'Health check',
            'GET  /state':         'Live automation-engine state (requires agent.py running)',
            'POST /predict':       'Classify single sensor reading',
            'POST /predict/batch': 'Classify multiple readings',
            'GET  /model/info':    'Model performance details',
        }
    })


@app.route('/state', methods=['GET'])
def get_state():
    """
    Current automation-engine state (Grid-Tied / Battery-Priority / Islanded /
    Curtailed), written continuously by agent.py's automation loop. This
    endpoint just reads that file — it does not run any decision logic
    itself, so it stays fast and stateless like the rest of this API.
    """
    if not os.path.exists(STATE_FILE):
        return jsonify({
            'agent_running': False,
            'state': None,
            'message': 'Automation engine not active yet — start it with: python src/agent.py',
        }), 200

    try:
        with open(STATE_FILE) as f:
            data = json.load(f)
        # If agent.py isn't actively ticking (crashed, closed, etc.), the
        # state file goes stale. Flag that clearly instead of silently
        # showing an old decision as if it were live.
        updated_at   = datetime.fromisoformat(data['updated_at'])
        age_sec      = (datetime.now() - updated_at).total_seconds()
        data['agent_running'] = age_sec < 15   # ~5 missed ticks at 3s/tick
        data['stale']          = age_sec >= 15
        return jsonify(data), 200
    except Exception as e:
        return jsonify({'agent_running': False, 'state': None, 'error': str(e)}), 200


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':      'healthy',
        'model_loaded': True,
        'classes':     CLASS_NAMES,
        'timestamp':   datetime.utcnow().isoformat() + 'Z',
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Classify a single sensor reading.

    Request body (JSON):
    {
        "Ipv": 1.572,
        "Vpv": 101.35,
        "Vdc": 144.14,
        "ia": -0.135,
        "ib": 0.490,
        "ic": -0.355,
        "va": 41.74,
        "vb": -149.87,
        "vc": 109.06
    }
    """
    if not request.is_json:
        return jsonify({'error': 'Request must be JSON'}), 400

    data = request.get_json()

    required = ['Ipv', 'Vpv', 'Vdc', 'ia', 'ib', 'ic', 'va', 'vb', 'vc']
    missing  = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        result = classify(data)
        result['input'] = {k: float(data[k]) for k in required}
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Classify multiple readings at once.

    Request body (JSON):
    {
        "readings": [
            {"Ipv": 1.57, "Vpv": 101.3, ...},
            {"Ipv": 1.49, "Vpv": 101.5, ...}
        ]
    }
    """
    if not request.is_json:
        return jsonify({'error': 'Request must be JSON'}), 400

    data     = request.get_json()
    readings = data.get('readings', [])

    if not readings:
        return jsonify({'error': 'No readings provided'}), 400
    if len(readings) > 1000:
        return jsonify({'error': 'Maximum 1000 readings per batch'}), 400

    results = []
    for i, reading in enumerate(readings):
        try:
            result = classify(reading)
            result['reading_index'] = i
            results.append(result)
        except Exception as e:
            results.append({'reading_index': i, 'error': str(e)})

    fault_summary = {}
    for r in results:
        if 'fault_detected' in r:
            fname = r['fault_detected']
            fault_summary[fname] = fault_summary.get(fname, 0) + 1

    return jsonify({
        'total_readings':  len(readings),
        'processed':       len(results),
        'fault_summary':   fault_summary,
        'results':         results,
        'timestamp':       datetime.utcnow().isoformat() + 'Z',
    }), 200


@app.route('/model/info', methods=['GET'])
def model_info():
    return jsonify({
        'algorithm':     'Random Forest Classifier',
        'n_estimators':  100,
        'features':      ['Ipv','Vpv','Vdc','ia','ib','ic','va','vb','vc',
                          'PV_Power','I_imbalance','V_imbalance'],
        'n_features':    12,
        'classes':       CLASS_NAMES,
        'n_classes':     len(CLASS_NAMES),
        'training_data': {
            'source':   'GPVS-Faults Dataset (Mendeley Data)',
            'reference':'Bakdi et al. (2020)',
            'samples':  50000,
            'split':    '80/20 train/test stratified',
        },
        'performance': {
            'random_forest': {'accuracy':91.97,'precision':92.12,'recall':91.97,'f1':92.00},
            'xgboost':       {'accuracy':90.30,'precision':90.49,'recall':90.30,'f1':90.33},
            'decision_tree': {'accuracy':82.16,'precision':83.39,'recall':82.16,'f1':82.16},
        },
        'optimization': {
            'grid_reduction_pct': 29.3,
            'cost_reduction_pct': 29.3,
            'pv_prediction_r2':   0.9999,
            'pv_prediction_rmse': 0.3160,
        }
    })


# ── RUN ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*55)
    print(" PV Microgrid Fault Detection API")
    print("="*55)
    print(f" Running at:  http://localhost:5000")
    print(f" Classes:     {CLASS_NAMES}")
    print(f" Model:       Random Forest (91.97% accuracy)")
    print("="*55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)