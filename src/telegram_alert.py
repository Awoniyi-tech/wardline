"""
Telegram Alert Module
======================
Sends real push notifications straight to your phone via a Telegram bot —
this is the "phone, wherever you are" piece of the system.

Setup (free, ~2 minutes):
  1. Open Telegram, search for "BotFather", start a chat, send /newbot
     and follow the prompts. It gives you a bot token.
  2. Search for your new bot by the username you gave it, and send it
     any message (e.g. "hi") so it can reply to your chat.
  3. Visit this URL in your browser (replace <TOKEN>):
     https://api.telegram.org/bot<TOKEN>/getUpdates
     Find "chat":{"id": ...} in the response — that number is your CHAT_ID.
  4. Put both values in your .env file:
     TELEGRAM_BOT_TOKEN=your_token_here
     TELEGRAM_CHAT_ID=your_chat_id_here

If these aren't set, alerts are silently skipped (the file-based alert log
in agent.py still works regardless).

Override and query commands (send any of these to your bot while agent.py is running):
  grid           -> force Grid-Tied (overrides weather-driven convenience switches)
  battery        -> force Battery-Priority
  auto           -> hand control back to the automation engine
  status         -> ask for current system state, battery, weather, and last fault
  battery status -> ask for battery SOC and readiness
  weather        -> ask for current weather summary
  help           -> list available Telegram commands

Note: real safety faults (Grid Anomaly -> Islanded, other faults -> Curtailed)
always take priority over a manual override — you can't override away a
genuine protective trip via chat, only weather/convenience decisions.
"""

import os
import requests
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root regardless of where this script is run from.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", None)
CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID", None)

SEVERITY_EMOJI = {
    'Normal':         '🟢',
    'PV Array Fault': '🟡',
    'Inverter Fault': '🟡',
    'Grid Anomaly':   '🔴',
    'Sensor Fault':   '🟠',
}

def is_configured():
    return bool(BOT_TOKEN and CHAT_ID)

def send_telegram_alert(fault, confidence, pv_power, strategy, timestamp):
    """Send a fault alert to Telegram. Returns True if sent, False otherwise."""
    if not is_configured():
        return False

    emoji = SEVERITY_EMOJI.get(fault, '⚪')
    fault_label = fault.replace('_', ' ')

    message = (
        f"{emoji} *Wardline Alert* — {fault_label}\n\n"
        f"🕐 Time: {timestamp}\n"
        f"📊 Confidence: {confidence:.1f}%\n"
        f"⚡ PV Power: {pv_power:.2f} W\n\n"
        f"*Recommended action ({strategy['mode']}):*\n"
        f"{strategy['action']}"
    )

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }

    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"[Telegram] Failed to send alert: {e}")
        return False


def send_telegram_message(text):
    """Send a plain confirmation/reply message (no fault formatting)."""
    if not is_configured():
        return False
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": CHAT_ID, "text": text}, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"[Telegram] Failed to send message: {e}")
        return False


# Recognised override commands. Accepts with or without a leading "/", and
# is case-insensitive, since people type commands inconsistently in chat.
KNOWN_COMMANDS = {
    'grid': 'Grid-Tied', 'grid-tied': 'Grid-Tied', 'gridtied': 'Grid-Tied',
    'battery': 'Battery-Priority', 'battery-priority': 'Battery-Priority',
    'battery priority': 'Battery-Priority',
    'battery status': 'BATTERY', 'battery state': 'BATTERY',
    'battery level': 'BATTERY', 'battery full': 'BATTERY',
    'is battery full': 'BATTERY', 'how charged is the battery': 'BATTERY',
    'what is the battery': 'BATTERY',
    'status': 'STATUS', 'state': 'STATUS', 'system status': 'STATUS',
    'what is the state': 'STATUS', 'what is the system state': 'STATUS',
    'weather': 'WEATHER', 'forecast': 'WEATHER', 'how is the weather': 'WEATHER',
    'what is the weather': 'WEATHER', 'weather at home': 'WEATHER',
    'what should i do': 'RECOMMEND', 'recommend': 'RECOMMEND',
    'recommendation': 'RECOMMEND', 'is it safe to leave': 'RECOMMEND',
    'should i leave': 'RECOMMEND', 'what do i do': 'RECOMMEND',
    'help': 'HELP', 'commands': 'HELP', 'menu': 'HELP',
    'auto': 'AUTO',  # special value: clears override, hands control back
}

def _resolve_command_text(text):
    if not text:
        return None
    if text in KNOWN_COMMANDS:
        return KNOWN_COMMANDS[text]

    # Match longer phrases first, so 'battery status' doesn't resolve to just 'battery'.
    for phrase in sorted(KNOWN_COMMANDS, key=lambda t: -len(t)):
        if phrase in text:
            return KNOWN_COMMANDS[phrase]
    return None


def get_commands(last_update_id):
    """
    Poll Telegram for new messages sent TO the bot since last_update_id, and
    parse any recognised override or query command out of them.

    This is a light-weight long-poll (timeout=0, i.e. returns immediately
    with whatever's queued) called once per agent tick — cheap enough to run
    every 3s without meaningfully loading Telegram's API.

    Returns: (commands: list[str], new_last_update_id: int)
      commands is a list of resolved command tokens found in new messages,
      oldest first.
    """
    if not is_configured():
        return [], last_update_id

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"
    params = {"offset": last_update_id + 1, "timeout": 0}
    try:
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[Telegram] Failed to poll for commands: {e}")
        return [], last_update_id

    commands = []
    newest_id = last_update_id
    for update in data.get('result', []):
        newest_id = max(newest_id, update['update_id'])
        msg = update.get('message', {})
        text = str(msg.get('text', '')).strip().lower().lstrip('/')
        cmd = _resolve_command_text(text)
        if cmd:
            commands.append(cmd)

    return commands, newest_id


if __name__ == '__main__':
    # Quick test: run this file directly to confirm your bot setup works
    if not is_configured():
        print("TELEGRAM_BOT_TOKEN and/or TELEGRAM_CHAT_ID not set in your environment.")
        print("See the docstring at the top of this file for setup steps.")
    else:
        ok = send_telegram_alert(
            fault="Grid Anomaly",
            confidence=91.5,
            pv_power=142.3,
            strategy={"mode": "Island", "action": "Test message from Wardline setup."},
            timestamp="12:00:00"
        )
        print("Test alert sent!" if ok else "Test alert failed — check your token/chat ID.")