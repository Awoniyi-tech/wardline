"""
PV Microgrid Autonomous Monitoring Agent
=========================================
This agent runs continuously, reads sensor data automatically,
calls the fault detection API, makes decisions, and takes actions
without any human intervention.

Run:  python agent.py
Logs: agent_log.db  (SQLite database)
      alerts.txt    (human-readable alert file)

Agent Loop:
  1. READ    - Load next sensor reading from data source
  2. DETECT  - Call /predict API to classify fault
  3. DECIDE  - Choose action based on fault severity
  4. ACT     - Execute action (log, alert, LLM report)
  5. SLEEP   - Wait for interval
  6. REPEAT
"""

import requests
import pandas as pd
import numpy as np
import sqlite3
import os
import time
import json
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from telegram_alert import send_telegram_alert, send_telegram_message, get_commands, is_configured as telegram_configured
from hardware_simulator import generate_reading
from weather import get_weather, describe_weather
from automation_engine import decide_state, simulate_battery, apply_state

# ── CONFIG ────────────────────────────────────────────────────────────────
API_URL      = "http://localhost:5000/predict"
BASE         = os.path.dirname(os.path.abspath(__file__))
ROOT         = os.path.dirname(BASE)
RAW_PATH     = os.path.join(ROOT, 'data', 'raw')
DB_PATH      = os.path.join(ROOT, 'agent_log.db')
ALERT_FILE   = os.path.join(ROOT, 'alerts.txt')
STATE_FILE   = os.path.join(ROOT, 'state.json')
INTERVAL_SEC = 3       # seconds between readings
MAX_READINGS = 200     # stop after this many (set to 0 for infinite)
INITIAL_BATTERY_SOC = 70.0
INITIAL_STATE        = 'Grid-Tied'
ALERT_COOLDOWN_SEC   = 120   # don't re-ping the phone for the SAME fault within 2 min;
                             # a genuinely NEW fault type always pings immediately

# Load .env from the project root regardless of where this script is run from.
load_dotenv(Path(ROOT) / ".env")

# Optional: set your Gemini API key here (or as an env var, see below) for
# LLM reports on critical faults. Leave as None to skip LLM reports.
# Get a free key at: https://aistudio.google.com/apikey
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", None)

# ── SEVERITY RULES ────────────────────────────────────────────────────────
# Defines what action to take for each fault type
ACTION_RULES = {
    'Normal':          {'action': 'LOG',      'alert': False, 'llm': False},
    'PV Array Fault':  {'action': 'LOG+ALERT','alert': True,  'llm': False},
    'Inverter Fault':  {'action': 'LOG+ALERT','alert': True,  'llm': False},
    'Grid Anomaly':    {'action': 'LOG+ALERT+LLM', 'alert': True,  'llm': True},
    'Sensor Fault':    {'action': 'LOG+ALERT','alert': True,  'llm': False},
}


def format_status_reply(current_state, battery_soc, weather_data, fault, severity, override_state):
    weather_summary = describe_weather(weather_data)
    override_text = 'active' if override_state else 'none'
    return (
        "📊 Wardline system status:\n"
        f"• Mode: {current_state}\n"
        f"• Battery SOC: {battery_soc:.1f}%\n"
        f"• Weather: {weather_summary}\n"
        f"• Last fault: {fault} ({severity})\n"
        f"• Manual override: {override_text}\n"
        "Send 'help' for available commands."
    )


def format_battery_reply(current_state, battery_soc, weather_data):
    is_daylight = weather_data.get('is_daylight', True)
    status = 'charging' if current_state == 'Grid-Tied' and is_daylight else 'discharging or idle'
    return (
        "🔋 Battery update:\n"
        f"• SOC: {battery_soc:.1f}%\n"
        f"• System mode: {current_state}\n"
        f"• Status: {status}\n"
        "If you want, send 'status' for a full system summary."
    )


def format_weather_reply(weather_data):
    weather_summary = describe_weather(weather_data)
    source = weather_data.get('source', 'unknown')
    fetched_at = weather_data.get('fetched_at', 'unknown')
    return (
        "☁️ Current weather summary:\n"
        f"• {weather_summary}\n"
        f"• Source: {source}\n"
        f"• Last updated: {fetched_at}\n"
        "This is the weather Wardline is using for its automation decisions."
    )


def format_help_reply():
    return (
        "Here are the commands I understand:\n"
        "• grid — force Grid-Tied mode\n"
        "• battery — force Battery-Priority mode\n"
        "• auto — return to automatic control\n"
        "• status — current system state\n"
        "• battery status — battery SOC and charge state\n"
        "• weather — current weather summary\n"
        "• what should I do — system recommendation based on current conditions\n"
        "• help — show this message again"
    )


def format_recommendation_reply(current_state, battery_soc, weather_data, fault, severity, override_state):
    weather_summary = describe_weather(weather_data)
    if current_state in ('Islanded', 'Curtailed'):
        return (
            "⚠️ Recommendation:\n"
            "A protective mode is active due to a detected fault.\n"
            f"Current mode: {current_state}. Last fault: {fault} ({severity}).\n"
            "Do not force changes until the fault is inspected.\n"
            "You can still send 'status' or 'weather' for more details."
        )

    advice = []
    if battery_soc >= 90:
        advice.append("Battery is nearly full")
    elif battery_soc <= 30:
        advice.append("Battery is low")
    else:
        advice.append(f"Battery is at {battery_soc:.1f}%")

    if weather_data.get('is_daylight', True) and weather_data.get('cloud_cover_pct', 0) < 70:
        advice.append("conditions look good for solar generation")
    elif weather_data.get('cloud_cover_pct') is not None:
        advice.append("weather is cloudy or uncertain")

    if override_state:
        advice.append(f"manual override is active ({override_state})")

    advice_line = "; ".join(advice)
    return (
        "✅ Recommendation:\n"
        f"Current mode: {current_state}.\n"
        f"{advice_line}.\n"
        "If you want the system to act automatically, send 'auto'.\n"
        "If you want to force a specific mode, send 'grid' or 'battery'."
    )

# ── DATABASE SETUP ────────────────────────────────────────────────────────
def init_database():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS readings (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp     TEXT,
            fault_detected TEXT,
            severity      TEXT,
            confidence_pct REAL,
            pv_power_w    REAL,
            action_taken  TEXT,
            alert_sent    INTEGER,
            llm_report    TEXT,
            raw_input     TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agent_stats (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_start   TEXT,
            total_readings  INTEGER DEFAULT 0,
            normal_count    INTEGER DEFAULT 0,
            fault_count     INTEGER DEFAULT 0,
            alert_count     INTEGER DEFAULT 0,
            last_updated    TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_reading(timestamp, fault, severity, confidence,
                pv_power, action, alert_sent, llm_report, raw_input):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO readings
        (timestamp, fault_detected, severity, confidence_pct,
         pv_power_w, action_taken, alert_sent, llm_report, raw_input)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (timestamp, fault, severity, confidence,
          pv_power, action, int(alert_sent), llm_report,
          json.dumps(raw_input)))
    conn.commit()
    conn.close()

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.execute("""
        SELECT fault_detected, COUNT(*) as count
        FROM readings GROUP BY fault_detected
    """)
    stats = dict(cur.fetchall())
    total = sum(stats.values())
    conn.close()
    return stats, total

# ── AUTOMATION STATE FILE ─────────────────────────────────────────────────
# Written every tick so api.py's /state endpoint (and the dashboard, via
# polling) can see the automation engine's current decision without needing
# a direct connection to this process.
def write_state_file(state, reason, battery_soc, weather, fault, changed, overridden=False):
    payload = {
        'state':                  state,
        'reason':                 reason,
        'battery_soc_pct':        battery_soc,
        'weather':                weather,
        'last_fault':             fault,
        'updated_at':             datetime.now().isoformat(),
        'state_changed_this_tick': changed,
        'manual_override':        overridden,
    }
    with open(STATE_FILE, 'w') as f:
        json.dump(payload, f, indent=2)

# ── DATA SOURCE ───────────────────────────────────────────────────────────
def load_sensor_stream():
    """Load all CSV files and create a continuous data stream."""
    file_labels = {
        'F0L':'Normal',          'F0M':'Normal',
        'F1L':'PV Array Fault',  'F1M':'PV Array Fault',
        'F2L':'Inverter Fault',  'F2M':'Inverter Fault',
        'F3L':'Grid Anomaly',    'F3M':'Grid Anomaly',
        'F4L':'Sensor Fault',    'F4M':'Sensor Fault',
    }
    frames = []
    for fname, label in file_labels.items():
        fpath = os.path.join(RAW_PATH, fname + '.csv')
        if os.path.exists(fpath):
            df = pd.read_csv(fpath).head(200)
            df['true_fault'] = label
            frames.append(df)
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)

# ── API CALL ──────────────────────────────────────────────────────────────
def call_api(row):
    """Send one sensor reading to the prediction API."""
    payload = {
        'Ipv': float(row.get('Ipv', 0)),
        'Vpv': float(row.get('Vpv', 0)),
        'Vdc': float(row.get('Vdc', 0)),
        'ia':  float(row.get('ia',  0)),
        'ib':  float(row.get('ib',  0)),
        'ic':  float(row.get('ic',  0)),
        'va':  float(row.get('va',  0)),
        'vb':  float(row.get('vb',  0)),
        'vc':  float(row.get('vc',  0)),
    }
    response = requests.post(API_URL, json=payload, timeout=5)
    response.raise_for_status()
    return response.json(), payload

# ── ALERT ACTION ──────────────────────────────────────────────────────────
def send_alert(timestamp, fault, confidence, pv_power, strategy, send_telegram=True):
    """Write alert to file always. Push a real Telegram notification only if
    send_telegram is True — lets the caller apply a cooldown to the phone
    push specifically, without ever losing anything from the file record."""
    alert_msg = (
        f"\n{'='*55}\n"
        f"[ALERT] FAULT ALERT -- {timestamp}\n"
        f"{'='*55}\n"
        f"Fault Detected : {fault.replace('_',' ')}\n"
        f"Confidence     : {confidence:.1f}%\n"
        f"PV Power       : {pv_power:.2f} W\n"
        f"Recommended    : {strategy['mode']} — {strategy['action']}\n"
        f"{'='*55}\n"
    )
    with open(ALERT_FILE, 'a') as f:
        f.write(alert_msg)

    telegram_sent = False
    if send_telegram:
        telegram_sent = send_telegram_alert(fault, confidence, pv_power, strategy, timestamp)
    return alert_msg.strip(), telegram_sent

# ── LLM REPORT (optional, Gemini free tier) ───────────────────────────────
def get_llm_report(fault, confidence, pv_power, strategy):
    """Call Gemini API to generate a plain-English maintenance report."""
    if GEMINI_API_KEY is None:
        return "LLM report: GEMINI_API_KEY not set. See README for setup."

    try:
        import requests as req
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
        )
        prompt = (
            f"A PV microgrid monitoring system has detected a {fault.replace('_',' ')} "
            f"with {confidence:.1f}% confidence. PV power output is {pv_power:.2f}W. "
            f"The recommended action is {strategy['mode']}: {strategy['action']}. "
            f"In 3 sentences, explain what this fault means technically and what a "
            f"maintenance engineer should check first."
        )
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        resp = req.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        return f"LLM report unavailable: {str(e)}"

# ── DISPLAY ───────────────────────────────────────────────────────────────
STATUS_ICON = {
    'Normal':          '[OK]  ',
    'PV Array Fault':  '[WARN]',
    'Inverter Fault':  '[WARN]',
    'Grid Anomaly':    '[CRIT]',
    'Sensor Fault':    '[WARN]',
}

def print_reading(n, timestamp, fault, confidence, pv_power,
                  action, true_fault, correct):
    icon    = STATUS_ICON.get(fault, '[??]  ')
    correct_mark = '[Y]' if correct else '[N]'
    print(f"[{n:04d}] {timestamp} | {icon} {fault:<18} "
          f"| {confidence:5.1f}% | {pv_power:7.2f}W "
          f"| {action:<15} | {correct_mark} (true: {true_fault})")

# ── MAIN AGENT LOOP ───────────────────────────────────────────────────────
def run_agent():
    print("\n" + "="*65)
    print(" PV MICROGRID AUTONOMOUS MONITORING AGENT")
    print("="*65)
    print(f" API endpoint : {API_URL}")
    print(f" Database     : {DB_PATH}")
    print(f" Alert file   : {ALERT_FILE}")
    print(f" Interval     : {INTERVAL_SEC}s per reading")
    print(f" Max readings : {MAX_READINGS if MAX_READINGS > 0 else 'Unlimited'}")
    print(f" Telegram     : {'configured — pushing to phone' if telegram_configured() else 'not configured (see src/telegram_alert.py)'}")
    print(f" Automation   : state machine active — Grid-Tied / Battery-Priority / Islanded / Curtailed")

    # Initialise
    init_database()
    stream = load_sensor_stream()
    synthetic_mode = stream is None

    if synthetic_mode:
        print(" Data source  : synthetic (hardware-calibrated) — no CSV found in data/raw/")
    else:
        print(f" Data source  : {len(stream)} rows loaded from data/raw/")

    print("="*65)
    print(" Press Ctrl+C to stop\n")
    print(f" {'#':>4}  {'Time':>8}  {'Fault':<20} {'Conf':>6}  "
          f"{'PV Power':>9}  {'Action':<15}  Match")
    print("-"*75)

    n_readings   = 0
    n_correct    = 0
    n_alerts     = 0
    session_start = datetime.now().isoformat()
    current_state = INITIAL_STATE
    battery_soc   = INITIAL_BATTERY_SOC
    override_state       = None   # None = no override, else 'Grid-Tied' / 'Battery-Priority'
    telegram_last_update  = 0     # tracks which Telegram messages we've already read
    last_alert_fault = None
    last_alert_time  = 0.0

    if telegram_configured():
        print(" Remote control: send 'grid', 'battery', or 'auto' to your bot to override weather-driven decisions\n")

    try:
        while True:
            if MAX_READINGS > 0 and n_readings >= MAX_READINGS:
                print(f"\n[DONE] Reached {MAX_READINGS} readings. Agent stopping.")
                break

            # Get next sensor reading — real CSV row if available, else
            # a synthetic hardware-calibrated reading (loops back to start
            # of the CSV stream when exhausted, in CSV mode).
            if synthetic_mode:
                reading_dict, target_class = generate_reading()
                row = pd.Series(reading_dict)
                row_true_fault = target_class
            else:
                idx = n_readings % len(stream)
                row = stream.iloc[idx]
                row_true_fault = str(row.get('true_fault', 'Unknown'))

            try:
                # ── STEP 1: DETECT ─────────────────────────────────────
                result, payload = call_api(row)

                fault      = result['fault_detected']
                severity   = result['severity']
                confidence = result['confidence_pct']
                strategy   = result['recommended_strategy']
                pv_power   = result['derived_features']['PV_Power_W']
                timestamp  = datetime.now().strftime("%H:%M:%S")
                true_fault = row_true_fault
                correct    = fault == true_fault

                # ── STEP 2: DECIDE ─────────────────────────────────────
                rules      = ACTION_RULES.get(fault, ACTION_RULES['Normal'])
                action_str = rules['action']

                # ── STEP 3: ACT ────────────────────────────────────────
                alert_sent = False
                llm_report = None

                if rules['alert']:
                    # Only ping the phone if this is a genuinely NEW fault type,
                    # or the cooldown window has passed for a repeated one —
                    # the file/DB log below still records every single reading
                    # regardless, so nothing is ever lost, only the phone push
                    # is throttled.
                    should_ping = (fault != last_alert_fault) or \
                                  (time.time() - last_alert_time >= ALERT_COOLDOWN_SEC)
                    alert_msg, telegram_sent = send_alert(timestamp, fault,
                                            confidence, pv_power, strategy,
                                            send_telegram=should_ping)
                    alert_sent = True
                    n_alerts  += 1
                    if telegram_sent:
                        print(f"       [Telegram] Push notification sent to phone.")
                        last_alert_fault = fault
                        last_alert_time  = time.time()
                    elif should_ping is False:
                        print(f"       [Telegram] Suppressed (same fault within {ALERT_COOLDOWN_SEC//60}min cooldown) — still logged.")

                if rules['llm'] and GEMINI_API_KEY:
                    llm_report = get_llm_report(fault, confidence,
                                                pv_power, strategy)

                # ── STEP 4: LOG ────────────────────────────────────────
                log_reading(timestamp, fault, severity, confidence,
                            pv_power, action_str, alert_sent,
                            llm_report, payload)

                # ── STEP 5: DISPLAY ────────────────────────────────────
                print_reading(n_readings+1, timestamp, fault, confidence,
                               pv_power, action_str, true_fault, correct)

                if llm_report:
                    print(f"       [LLM] {llm_report[:120]}...")

                # ── AUTOMATION ENGINE (SENSE weather + battery -> DECIDE) ──
                # Runs every tick regardless of fault status — this is what
                # actually watches conditions and decides Grid-Tied vs.
                # Battery-Priority vs. Islanded vs. Curtailed, the way a real
                # EMS controller would (see automation_engine.py for the
                # rules). Weather itself is cached internally and only hits
                # the network every ~15 min, so this stays fast every tick.
                weather_data = get_weather()
                battery_soc  = simulate_battery(battery_soc, current_state,
                                                 weather_data.get('is_daylight', True))

                # ── REMOTE OVERRIDE / QUERY (poll Telegram) ──
                # Cheap: returns immediately with whatever's queued, so this
                # doesn't slow down the 3s tick even when Telegram is unreachable.
                commands, telegram_last_update = get_commands(telegram_last_update)
                for cmd in commands:
                    if cmd == 'AUTO':
                        override_state = None
                        send_telegram_message("🔄 Back to automatic control.")
                        print("       [OVERRIDE] Cleared — automation engine back in control")
                    elif cmd == 'Grid-Tied' or cmd == 'Battery-Priority':
                        override_state = cmd
                        send_telegram_message(f"🔧 Manual override: forcing {cmd}. Send 'auto' to resume automatic control.")
                        print(f"       [OVERRIDE] Manual override set to {cmd}")
                    elif cmd == 'STATUS':
                        reply = format_status_reply(current_state, battery_soc,
                                                    weather_data, fault, severity,
                                                    override_state)
                        send_telegram_message(reply)
                        print("       [Telegram] Sent status reply.")
                    elif cmd == 'BATTERY':
                        reply = format_battery_reply(current_state, battery_soc,
                                                     weather_data)
                        send_telegram_message(reply)
                        print("       [Telegram] Sent battery status reply.")
                    elif cmd == 'WEATHER':
                        reply = format_weather_reply(weather_data)
                        send_telegram_message(reply)
                        print("       [Telegram] Sent weather reply.")
                    elif cmd == 'RECOMMEND':
                        reply = format_recommendation_reply(current_state, battery_soc,
                                                           weather_data, fault, severity,
                                                           override_state)
                        send_telegram_message(reply)
                        print("       [Telegram] Sent recommendation reply.")
                    elif cmd == 'HELP':
                        reply = format_help_reply()
                        send_telegram_message(reply)
                        print("       [Telegram] Sent help reply.")
                    else:
                        # Unknown commands are ignored at the parser layer.
                        pass
                new_state, reason = decide_state(fault, weather_data,
                                                  battery_soc, current_state)

                # A manual override can only replace a convenience decision
                # (Grid-Tied / Battery-Priority) — a genuine safety trip
                # (Islanded / Curtailed) always wins, so a chat command can
                # never override away real fault protection.
                overridden = False
                if override_state and new_state in ('Grid-Tied', 'Battery-Priority'):
                    new_state  = override_state
                    reason     = f"Manual override via Telegram — held at {override_state}."
                    overridden = True

                state_changed = new_state != current_state
                if state_changed:
                    print(f"       [STATE] {current_state} -> {new_state}  ({reason})")
                current_state = new_state
                apply_state(current_state, reason)   # no-op until hardware exists
                write_state_file(current_state, reason, battery_soc,
                                  weather_data, fault, state_changed, overridden)

                n_readings += 1
                if correct:
                    n_correct += 1

            except requests.exceptions.ConnectionError:
                print(f"[{n_readings+1:04d}] [ERROR] API not reachable. "
                      f"Is api.py running? Retrying in 5s...")
                time.sleep(5)
                continue
            except Exception as e:
                print(f"[{n_readings+1:04d}] [ERROR] {e}")
                n_readings += 1

            time.sleep(INTERVAL_SEC)

    except KeyboardInterrupt:
        print("\n\n Agent stopped by user.")

    # ── FINAL SUMMARY ─────────────────────────────────────────────────────
    stats, total = get_stats()
    acc = (n_correct / n_readings * 100) if n_readings > 0 else 0

    print("\n" + "="*65)
    print(" SESSION SUMMARY")
    print("="*65)
    print(f" Total readings  : {n_readings}")
    print(f" Live accuracy   : {acc:.1f}%")
    print(f" Alerts sent     : {n_alerts}")
    print(f" Fault breakdown :")
    for fault, count in sorted(stats.items()):
        pct = count / total * 100 if total > 0 else 0
        print(f"   {fault:<22}: {count:>4}  ({pct:.1f}%)")
    print(f"\n Database saved  : {DB_PATH}")
    print(f" Alerts saved    : {ALERT_FILE}")
    print("="*65)


if __name__ == '__main__':
    run_agent()