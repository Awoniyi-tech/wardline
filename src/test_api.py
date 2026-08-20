"""
Test script for PV Microgrid Fault Detection API
Run api.py first, then run this script.
Usage: python test_api.py
"""

import requests
import json

BASE_URL = "http://localhost:5000"

def print_result(title, response):
    print(f"\n{'='*55}")
    print(f" {title}")
    print('='*55)
    print(json.dumps(response.json(), indent=2))

# ── TEST 1: API INFO ──────────────────────────────────────────────────────
print("\nTesting API...")
r = requests.get(f"{BASE_URL}/")
print_result("GET / — API Info", r)

# ── TEST 2: HEALTH CHECK ──────────────────────────────────────────────────
r = requests.get(f"{BASE_URL}/health")
print_result("GET /health — Health Check", r)

# ── TEST 3: PREDICT NORMAL OPERATION ─────────────────────────────────────
normal_reading = {
    "Ipv": 1.572327,
    "Vpv": 101.3489,
    "Vdc": 144.1406,
    "ia":  -0.13513,
    "ib":  0.490112,
    "ic":  -0.35499,
    "va":  41.74454,
    "vb":  -149.873,
    "vc":  109.0646
}
r = requests.post(f"{BASE_URL}/predict", json=normal_reading)
print_result("POST /predict — Normal Operation Reading", r)

# ── TEST 4: PREDICT FAULT CONDITION ──────────────────────────────────────
fault_reading = {
    "Ipv": 0.5,
    "Vpv": 45.0,
    "Vdc": 80.0,
    "ia":  -1.5,
    "ib":  2.1,
    "ic":  -0.8,
    "va":  20.0,
    "vb":  -180.0,
    "vc":  60.0
}
r = requests.post(f"{BASE_URL}/predict", json=fault_reading)
print_result("POST /predict — Fault Condition Reading", r)

# ── TEST 5: BATCH PREDICTION ──────────────────────────────────────────────
batch = {
    "readings": [normal_reading, fault_reading, normal_reading]
}
r = requests.post(f"{BASE_URL}/predict/batch", json=batch)
result = r.json()
print(f"\n{'='*55}")
print(" POST /predict/batch — 3 Readings")
print('='*55)
print(f"  Total readings:  {result['total_readings']}")
print(f"  Fault summary:   {result['fault_summary']}")
for res in result['results']:
    print(f"  Reading {res['reading_index']}: "
          f"{res.get('fault_detected','ERROR')} "
          f"({res.get('confidence_pct',0):.1f}%)")

# ── TEST 6: MODEL INFO ────────────────────────────────────────────────────
r = requests.get(f"{BASE_URL}/model/info")
result = r.json()
print(f"\n{'='*55}")
print(" GET /model/info — Performance Summary")
print('='*55)
for model, perf in result['performance'].items():
    print(f"  {model:<15}: Accuracy={perf['accuracy']}%  F1={perf['f1']}%")
print(f"  Grid reduction : {result['optimization']['grid_reduction_pct']}%")
print(f"  PV prediction R²: {result['optimization']['pv_prediction_r2']}")

print("\n✅ All tests complete.")
