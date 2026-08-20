"""
Wardline — Automation & Control Engine
=======================================
The DECIDE layer of the sense -> detect -> decide -> act loop.

Owns:
  - The system state machine: Grid-Tied / Battery-Priority / Islanded / Curtailed
  - A battery State-of-Charge simulator (stand-in for a real BMS reading)
  - The rules that combine fault detection + live weather + battery + time-of-day
    into one automatic decision — the same layered-signal approach real EMS
    controllers use (e.g. Tesla Powerwall's Storm Watch), rather than trusting
    any single trigger.

SCOPE, STATED PLAINLY: this module decides WHAT the system should do and WHY,
and logs that decision. It does not physically actuate hardware — there is no
relay/contactor wired in yet. Wiring a real actuation call (Modbus/GPIO) in
where `# ACTUATION HOOK` is marked below is the next step once physical
hardware exists.
"""

STATES = ['Grid-Tied', 'Battery-Priority', 'Islanded', 'Curtailed']

# Faults that require isolating from the utility grid entirely.
ISLANDING_FAULTS = {'Grid Anomaly'}
# Faults that require isolating the faulty segment; grid connection itself is fine.
CURTAILING_FAULTS = {'PV Array Fault', 'Inverter Fault', 'Sensor Fault'}

# Weather thresholds — deliberately layered rather than single-trigger. Real
# storm-watch systems that rely on one signal (e.g. "warning issued: yes/no")
# suffer false positives over wide alert areas and misses when no formal
# warning was issued at all. Combining cloud cover + rain probability +
# time-to-sunset independently is more robust than trusting any one alone.
CLOUD_COVER_THRESHOLD_PCT  = 70
RAIN_PROBABILITY_THRESHOLD = 50
SUNSET_WARNING_MINUTES     = 45

# Battery simulation constants (percent State-of-Charge per 3s tick).
BATTERY_CHARGE_RATE    = 0.4   # while Grid-Tied + daylight
BATTERY_DISCHARGE_RATE = 0.6   # while Battery-Priority / Islanded
BATTERY_MIN_SOC, BATTERY_MAX_SOC = 5, 100


def simulate_battery(prev_soc, state, is_daylight):
    """
    Advances a simple simulated State-of-Charge by one tick. Stands in for a
    real BMS reading until physical hardware is wired in — everything
    downstream of this function treats SOC identically whether it came from
    simulation or a real battery, so swapping in real hardware later doesn't
    require touching decide_state() at all.
    """
    soc = prev_soc
    if state == 'Grid-Tied' and is_daylight:
        soc += BATTERY_CHARGE_RATE
    elif state in ('Battery-Priority', 'Islanded'):
        soc -= BATTERY_DISCHARGE_RATE
    elif state == 'Curtailed':
        soc -= BATTERY_DISCHARGE_RATE * 0.3  # light draw only
    return round(max(BATTERY_MIN_SOC, min(BATTERY_MAX_SOC, soc)), 1)


def decide_state(fault, weather, battery_soc, current_state):
    """
    The core DECIDE step. Pure function — same inputs always produce the same
    decision, deliberately, so any single decision can be reproduced and
    explained on its own rather than depending on hidden internal state.

    Returns: (new_state: str, reason: str)
    """
    is_daylight    = weather.get('is_daylight', True)
    cloud_cover    = weather.get('cloud_cover_pct')
    rain_prob      = weather.get('rain_probability_pct')
    mins_to_sunset = weather.get('minutes_to_sunset')

    # ── Priority 1: faults always override weather-driven logic ──────────
    if fault in ISLANDING_FAULTS:
        return 'Islanded', 'Grid Anomaly detected — isolating from utility to protect equipment.'

    if fault in CURTAILING_FAULTS:
        return 'Curtailed', f'{fault} detected — isolating faulty segment pending inspection.'

    # ── Priority 2: battery protection overrides weather logic ───────────
    if battery_soc <= BATTERY_MIN_SOC + 3 and current_state in ('Battery-Priority', 'Islanded'):
        return 'Grid-Tied', f'Battery critically low ({battery_soc}%) — reverting to grid to protect battery health.'

    # ── Priority 3: weather-driven pre-emptive switching (fault-free) ────
    triggers = []
    if mins_to_sunset is not None and 0 <= mins_to_sunset <= SUNSET_WARNING_MINUTES:
        triggers.append(f'sunset in {mins_to_sunset} min')
    if cloud_cover is not None and cloud_cover >= CLOUD_COVER_THRESHOLD_PCT:
        triggers.append(f'cloud cover {cloud_cover:.0f}%')
    if rain_prob is not None and rain_prob >= RAIN_PROBABILITY_THRESHOLD:
        triggers.append(f'rain probability {rain_prob:.0f}%')

    if triggers:
        return 'Battery-Priority', 'Pre-emptive switch — ' + ', '.join(triggers) + '.'

    # ── Default: healthy, clear, daylight ─────────────────────────────────
    if is_daylight:
        return 'Grid-Tied', 'Clear conditions, normal daylight operation.'
    return 'Battery-Priority', 'Night-time — running on battery reserve.'


def apply_state(state, reason):
    """
    # ACTUATION HOOK
    This is where a real deployment would call out to physical hardware —
    e.g. a Modbus command to an inverter/relay to actually island the system
    or switch battery priority. Today this is intentionally a no-op: there is
    no relay wired in yet. Logging and dashboard display happen independently
    of this function in agent.py, so the rest of the system already works
    correctly without it — this is purely the last-mile hook for later.
    """
    pass
