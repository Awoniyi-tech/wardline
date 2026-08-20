# Wardline — Microgrid Fault Diagnosis & Protection System

A full-stack system that detects faults in a solar (PV) microgrid in real time,
recommends a battery/grid management strategy, pushes a live alert straight to
a phone, and displays it all on a live single-line diagram — no human needed
to read a chart and decide what to do.

> **Note on attribution:** the fault-detection and energy-optimization models
> in this project were originally built for a friend's final year thesis
> (University of Ilorin). The system layer — API, autonomous agent, live
> dashboard, alerting, and simulator — was engineered on top of that model as
> a separate systems-integration project.

---

## What this system actually does

Most student PV projects stop at "I trained a model with 92% accuracy."
This one goes further — it wraps that model in a working system:

```
 Sensor reading
      │
      ▼
 [ api.py ]  Flask API — classifies the fault + looks up a battery strategy
      │
      ▼
 [ agent.py ]  Autonomous loop — reads → detects → decides → logs → alerts
      │
      ├──► SQLite log + alert file
      ├──► Telegram push notification straight to your phone
      └──► AI-generated plain-English report for critical faults (Gemini)
      │
      ▼
 [ web/index.html ]  Wardline dashboard — live single-line diagram,
                      fault/strategy readout, manual test mode, live API mode
```

- **Detects 5 fault types** (Normal, PV Array Fault, Inverter Fault, Grid
  Anomaly, Sensor Fault) from 9 raw sensor values, using a Random Forest
  classifier (~92% accuracy)
- **Recommends a battery/grid strategy** for each fault automatically
- **Runs unattended** — `agent.py` keeps reading, deciding, and logging on its
  own, with no one pressing buttons
- **Alerts you on your phone** — a real Telegram push notification fires the
  moment a fault is detected, wherever you are
- **Explains critical faults in plain English** using Gemini
- **Shows it all on a live single-line diagram** — the actual schematic an
  electrical engineer would draw for this system, with the exact faulted
  component highlighted in real time
- **Applies to homes too, not just microgrid setups** — the strategies are
  generic PV + battery + grid logic

---

## The dashboard (`web/index.html`)

A single, self-contained HTML file — no build step, no server required to
view it. Open it directly in a browser, or drop it on Netlify/GitHub Pages.

Three modes, switchable by tab:

1. **Live demo stream** — a self-contained simulation calibrated to the real
   dataset's statistics, so it works standalone with no backend running.
   Defaults to **paused**, showing one calm example reading — it does not
   auto-blast data at you the moment the page loads. When you press play,
   pace is deliberately controllable: **Calm (8s) / Normal (4s) / Rapid
   (1.5s) / custom seconds** — a portfolio visitor who just wants to glance
   at it gets a readable, calm view, not a strobing feed.
2. **Test a reading** — manually set all 9 sensor values and see the exact
   diagnosis and strategy for that specific input.
3. **Connect live API** — point it at a running `api.py` instance
   (e.g. `http://localhost:5000`) to see real trained-model predictions
   instead of the simulation. CORS is enabled on the API for this.

The demo mode's classification logic is a simplified, clearly-labeled stand-in
for the real model — tuned and Monte-Carlo tested to behave sensibly (see
`docs/demo-logic-notes.md` if you want the details), not the actual trained
Random Forest. The **Connect Live API** mode is what shows genuine model
output.

---

## Project structure

```
pv_microgrid_system/
├── web/
│   └── index.html              Wardline dashboard — the portfolio-facing UI
├── src/
│   ├── api.py                  Flask API — serves predictions + strategy (CORS-enabled)
│   ├── agent.py                Autonomous agent — replays historical data as a live demo
│   ├── telegram_alert.py       Sends real push notifications to your phone
│   ├── hardware_simulator.py   Generates a genuine live sensor stream (no hardware needed)
│   ├── dashboard_manual.py     Streamlit — manual sensor input (legacy, superseded by web/)
│   ├── dashboard_live.py       Streamlit — live dashboard (legacy, superseded by web/)
│   ├── model_training.py       Full model training + evaluation pipeline
│   ├── xgb_tuning.py           XGBoost hyperparameter tuning
│   └── test_api.py             API test script
├── models/                     Trained model files (.pkl)
├── scaler/                     Feature scaler + class names (real, fitted on GPVS-Faults data)
├── notebooks/                  Original analysis notebooks (data → model, step by step)
├── docs/
│   ├── figures/                 All evaluation charts
│   └── tables/                  Performance + optimization summary tables
├── data/raw/                    Put your CSV sensor files here (see setup)
├── requirements.txt
└── .env.example                 Copy to .env — Gemini + Telegram credentials
```

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# then edit .env: add GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
```

Telegram setup steps (free, ~2 minutes) are in the docstring at the top of
`src/telegram_alert.py`. Run that file directly to send yourself a test alert.

`scaler/scaler.pkl` and `scaler/class_names.csv` are included and were
generated directly from the real GPVS-Faults dataset (Bakdi et al., 2020),
following the exact preprocessing pipeline in `src/model_training.py`
(5,000 sampled rows per fault file, 9 raw features + 3 engineered features,
StandardScaler, seed=42). No synthetic or placeholder statistics are used
anywhere in the trained model or its preprocessing.

### Run the system

```bash
# Terminal 1 — start the API
python src/api.py

# Open the dashboard
open web/index.html
# → use "Connect live API" tab, or just explore "Live demo stream" standalone

# Terminal 2 (optional) — autonomous agent with Telegram alerts + logging
python src/hardware_simulator.py     # simulated live sensor stream, OR
python src/agent.py                  # replays historical CSV data as a live demo
```

---

## Model performance

| Classifier | Accuracy | F1-Score |
|---|---|---|
| Decision Tree | ~82.16% | ~82.16% |
| Random Forest | ~91.97% | ~92.00% |
| XGBoost (Baseline) | ~90.30% | ~90.33% |
| **XGBoost (Tuned)** | **~93.71%** | **~93.72%** |

**PV Power Predictor:** R² ≈ 1.0000, RMSE ≈ 0.156 W
**Optimization result:** ~29.3% reduction in grid import cost using fault-aware
battery management vs. a baseline strategy.

Full evaluation figures are in `docs/figures/`, and summary tables are in
`docs/tables/`.

---

## Verified working end-to-end (real data)

Tested against real rows sampled directly from the GPVS-Faults experiment files:

| Actual fault (from dataset) | Predicted | Confidence |
|---|---|---|
| Normal | Grid Anomaly ❌ | 74% |
| PV Array Fault | PV Array Fault ✅ | 92% |
| Inverter Fault | Inverter Fault ✅ | 77% |
| Grid Anomaly | Grid Anomaly ✅ | 46% |
| Sensor Fault | Sensor Fault ✅ | 87% |

4/5 correct on a small, unfiltered sample — consistent with the model's real
~92% test accuracy. The one miss is shown here deliberately, not hidden: a
single misclassified reading is expected behavior at this accuracy level, not
a bug in the system.

---

## What's simulated vs. what's real

- The **model** is real — trained on the GPVS-Faults dataset (Bakdi et al.,
  2020), a real laboratory PV microgrid dataset.
- The **live sensor feed** is currently simulated (`hardware_simulator.py`
  generates realistic values; `agent.py` replays historical rows). Neither
  uses physical sensor hardware.
- The **dashboard's standalone demo mode** uses a simplified rule-based
  stand-in for illustration, clearly labeled as such in the UI. Its **Connect
  Live API** mode shows the real trained model's output.
- The **architecture is hardware-ready** — a real sensor device would just
  POST the same 9 values to `/predict`; nothing else in the system would need
  to change.
- **Telegram alerts and the Gemini report are real**, functioning integrations
  — not mocked — once you add your own free API keys.

---

## Notes

- Random operations use `random_state=42` for reproducibility.
- Dataset: GPVS-Faults (Bakdi et al., 2020) — Mendeley Data, CC BY 4.0.
- Institution: University of Ilorin, Department of Telecommunications Science.
