import React, { useState, useEffect, useRef, useCallback } from "react";
import { Zap, Sliders, AlertTriangle, CheckCircle2, Power, Send, Wifi, WifiOff, ChevronRight, Sun, Battery, BatteryLow, Cloud, CloudRain, Sunset, ServerCrash, Smartphone } from "lucide-react";

// ── Design tokens ─────────────────────────────────────────────────────────
// void #070B10 · panel #0E151D · panel-raised #131C26 · line #22303E
// cell-blue (PV / healthy) #3C82F6 · solar-amber (energy / manual / warn) #F2A33B
// fault-red #EF4A56 · safe-green #34D399

const CLASS_NAMES = ["Normal", "PV Array Fault", "Inverter Fault", "Grid Anomaly", "Sensor Fault"];

const FAULT_META = {
  "Normal":          { color: "#34D399", node: null },
  "PV Array Fault":  { color: "#F2A33B", node: "pv" },
  "Inverter Fault":  { color: "#F2A33B", node: "inv" },
  "Grid Anomaly":    { color: "#EF4A56", node: "grid" },
  "Sensor Fault":    { color: "#F2A33B", node: "sensor" },
};

const STATE_META = {
  "Grid-Tied":        { color: "#4C93FF", desc: "Normal daylight operation" },
  "Battery-Priority": { color: "#34D399", desc: "Running on battery reserve" },
  "Islanded":         { color: "#EF4A56", desc: "Disconnected from utility grid" },
  "Curtailed":        { color: "#F2A33B", desc: "Faulty segment isolated" },
};

// ── Empirically-calibrated anchors ─────────────────────────────────────
// These are not assumed PV electrical ranges — they were found by directly
// querying the trained model with a broad randomized search, identifying a
// stable region per class, then verifying it holds under jitter (+-2% for
// Normal, +-5% for faults) and re-validating end-to-end through the live
// /predict API at 100% hit rate. Kept identical to src/hardware_simulator.py
// so the browser's synthetic stream and the backend agent behave the same way.
const ANCHORS = {
  "Normal": [{ Ipv: 2.5837, Vpv: 91.5743, Vdc: 160.3246, ia: -0.6205, ib: 1.2212, ic: -1.1953, va: 84.5882, vb: -189.9817, vc: 145.8452 }, 0.02],
  "PV Array Fault": [{ Ipv: 1.1154, Vpv: 116.9630, Vdc: 146.8620, ia: 0.5563, ib: 1.1951, ic: -1.3178, va: 124.6547, vb: 115.6481, vc: -1.2998 }, 0.05],
  "Inverter Fault": [{ Ipv: 3.2054, Vpv: 82.7144, Vdc: 92.8903, ia: -0.5761, ib: -0.3735, ic: -0.6700, va: -100.9301, vb: -153.0357, vc: 215.5041 }, 0.05],
  "Grid Anomaly": [{ Ipv: 1.8289, Vpv: 101.8229, Vdc: 172.5436, ia: -0.0168, ib: -0.0733, ic: -0.0464, va: 118.0643, vb: 117.7610, vc: -82.5999 }, 0.05],
  "Sensor Fault": [{ Ipv: 2.0548, Vpv: 76.8900, Vdc: 121.2127, ia: -0.1273, ib: 0.1920, ic: 0.4946, va: -235.7648, vb: 235.9057, vc: -241.9293 }, 0.05],
};
const FAULT_CLASSES = ["PV Array Fault", "Inverter Fault", "Grid Anomaly", "Sensor Fault"];
const FAULT_INJECTION_CHANCE = 0.15;

function jittered(anchor, pct) {
  const r = {};
  for (const [k, v] of Object.entries(anchor)) {
    const delta = (Math.random() * 2 - 1) * pct * (v !== 0 ? Math.abs(v) : 1);
    r[k] = +(v + delta).toFixed(4);
  }
  return r;
}

// Generates a random reading, anchored to a validated class region.
// Returns { reading, targetClass } — targetClass is one of the model's real
// class names, useful for MANUAL mode's "expected vs actual" comparison.
function randomReading(forcedClass = null) {
  const targetClass = forcedClass || (Math.random() < FAULT_INJECTION_CHANCE
    ? FAULT_CLASSES[Math.floor(Math.random() * FAULT_CLASSES.length)]
    : "Normal");
  const [anchor, jitter] = ANCHORS[targetClass];
  return { reading: jittered(anchor, jitter), targetClass };
}

const MANUAL_TESTS = [
  { id: "normal", label: "Normal reading", desc: "Healthy baseline — calibrated against the live model", targetClass: "Normal" },
  { id: "pv", label: "PV Array Fault", desc: "Calibrated PV Array Fault region", targetClass: "PV Array Fault" },
  { id: "inv", label: "Inverter Fault", desc: "Calibrated Inverter Fault region", targetClass: "Inverter Fault" },
  { id: "grid", label: "Grid Anomaly", desc: "Calibrated Grid Anomaly region", targetClass: "Grid Anomaly" },
  { id: "sensor", label: "Sensor Fault", desc: "Calibrated Sensor Fault region", targetClass: "Sensor Fault" },
];

// ── Breaker-style mode switch ────────────────────────────────────────────
function ModeBreaker({ mode, setMode }) {
  const isAuto = mode === "auto";
  return (
    <div className="relative flex items-stretch rounded-lg border border-[#22303E] bg-[#070B10] p-1 shadow-[inset_0_2px_4px_rgba(0,0,0,0.6)]">
      <div
        className="absolute top-1 bottom-1 rounded-md transition-all duration-300 ease-out shadow-[0_2px_10px_rgba(0,0,0,0.5)]"
        style={{
          left: isAuto ? "4px" : "50%",
          width: "calc(50% - 4px)",
          background: isAuto
            ? "linear-gradient(180deg, #4C93FF 0%, #2E6FE0 100%)"
            : "linear-gradient(180deg, #F2A33B 0%, #D9862A 100%)",
        }}
      />
      <button onClick={() => setMode("auto")} className="relative z-10 flex items-center gap-2 px-5 py-2.5 text-sm font-semibold tracking-wide transition-colors"
        style={{ color: isAuto ? "#070B10" : "#5C6B7A" }}>
        <Zap size={15} strokeWidth={2.5} /> AUTO
      </button>
      <button onClick={() => setMode("manual")} className="relative z-10 flex items-center gap-2 px-5 py-2.5 text-sm font-semibold tracking-wide transition-colors"
        style={{ color: !isAuto ? "#070B10" : "#5C6B7A" }}>
        <Sliders size={15} strokeWidth={2.5} /> MANUAL
      </button>
    </div>
  );
}

function Panel({ title, children, className = "" }) {
  return (
    <div className={`rounded-xl border border-[#22303E] bg-[#0E151D] p-5 ${className}`}>
      {title && <div className="mb-4 text-[11px] font-semibold uppercase tracking-[0.14em] text-[#5C6B7A]">{title}</div>}
      {children}
    </div>
  );
}

function ConfidenceBar({ label, pct, active }) {
  return (
    <div className="flex items-center gap-3 py-1.5">
      <span className={`w-32 shrink-0 font-mono text-sm ${active ? "text-[#E7EDF3]" : "text-[#5C6B7A]"}`}>{label}</span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#161F2A]">
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${pct}%`, background: active ? FAULT_META[label]?.color || "#4C93FF" : "#2A3646" }} />
      </div>
      <span className="w-10 text-right font-mono text-xs text-[#5C6B7A]">{pct}%</span>
    </div>
  );
}

// ── Signature element: live single-line power diagram ───────────────────
function PowerFlowDiagram({ faultNode, active }) {
  const nodes = [
    { id: "pv",     label: "PV ARRAY",  x: 60 },
    { id: "inv",    label: "INVERTER",  x: 260 },
    { id: "bus",    label: "AC BUS",    x: 460 },
    { id: "grid",   label: "GRID TIE",  x: 660 },
  ];
  const isFaulted = (id) => faultNode === id;

  return (
    <svg viewBox="0 0 760 160" className="w-full h-auto">
      <defs>
        <linearGradient id="flow" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="#4C93FF" stopOpacity="0" />
          <stop offset="50%" stopColor="#4C93FF" stopOpacity="1" />
          <stop offset="100%" stopColor="#4C93FF" stopOpacity="0" />
        </linearGradient>
      </defs>

      {/* connecting lines */}
      {[0, 1, 2].map((i) => {
        const x1 = nodes[i].x + 55, x2 = nodes[i + 1].x - 55;
        const faulted = isFaulted(nodes[i].id) || isFaulted(nodes[i + 1].id);
        return (
          <g key={i}>
            <line x1={x1} y1={70} x2={x2} y2={70} stroke={faulted ? "#EF4A56" : "#22303E"} strokeWidth="2" />
            {active && !faulted && (
              <rect x={x1} y={67} width="18" height="6" rx="3" fill="url(#flow)">
                <animate attributeName="x" from={x1} to={x2 - 18} dur="1.8s" repeatCount="indefinite" />
              </rect>
            )}
          </g>
        );
      })}

      {/* nodes */}
      {nodes.map((n) => {
        const faulted = isFaulted(n.id);
        return (
          <g key={n.id}>
            <rect x={n.x - 50} y={35} width="100" height="70" rx="10"
              fill={faulted ? "#231215" : "#0E151D"}
              stroke={faulted ? "#EF4A56" : "#22303E"} strokeWidth={faulted ? "2" : "1.5"} />
            {faulted && (
              <rect x={n.x - 50} y={35} width="100" height="70" rx="10" fill="none" stroke="#EF4A56" strokeWidth="2" opacity="0.6">
                <animate attributeName="opacity" values="0.6;0.1;0.6" dur="1.4s" repeatCount="indefinite" />
              </rect>
            )}
            <circle cx={n.x} cy={70} r="6" fill={faulted ? "#EF4A56" : n.id === "pv" ? "#F2A33B" : "#4C93FF"} />
            <text x={n.x} y={122} textAnchor="middle" className="font-mono" fill={faulted ? "#EF4A56" : "#5C6B7A"} fontSize="11" letterSpacing="0.5">
              {n.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

// ── Automation state panel — reflects agent.py's background loop ────────
function AutomationStatePanel({ apiUrl }) {
  const [data, setData] = useState(null);
  const [reachable, setReachable] = useState(true);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch(`${apiUrl}/state`);
        const json = await res.json();
        if (!cancelled) { setData(json); setReachable(true); }
      } catch (e) {
        if (!cancelled) setReachable(false);
      }
    };
    poll();
    const id = setInterval(poll, 4000);
    return () => { cancelled = true; clearInterval(id); };
  }, [apiUrl]);

  if (!reachable) {
    return (
      <Panel title="Automation Engine">
        <div className="flex items-center gap-2 text-sm text-[#5C6B7A]">
          <ServerCrash size={15} /> Can't reach the API at {apiUrl}
        </div>
      </Panel>
    );
  }

  if (!data || !data.agent_running) {
    return (
      <Panel title="Automation Engine">
        <div className="flex items-center gap-2 text-sm text-[#5C6B7A]">
          <ServerCrash size={15} />
          {data?.stale ? "Automation engine stopped ticking — " : "Automation engine not running — "}
          start it with <code className="rounded bg-[#161F2A] px-1.5 py-0.5 font-mono text-xs text-[#F2A33B]">python src/agent.py</code>
        </div>
      </Panel>
    );
  }

  const meta = STATE_META[data.state] || STATE_META["Grid-Tied"];
  const soc = data.battery_soc_pct ?? 0;
  const socColor = soc <= 15 ? "#EF4A56" : soc <= 40 ? "#F2A33B" : "#34D399";
  const w = data.weather || {};

  return (
    <Panel title={data.manual_override ? "Automation Engine — Manual Override Active" : "Automation Engine — Live State"}>
      <div className="flex flex-wrap items-start justify-between gap-6">
        <div>
          <div className="mb-1 flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: meta.color, boxShadow: `0 0 8px ${meta.color}` }} />
            <span className="font-display text-2xl font-semibold" style={{ color: meta.color }}>{data.state}</span>
            {data.manual_override && (
              <span className="flex items-center gap-1 rounded-full border border-[#F2A33B]/40 bg-[#F2A33B]/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[#F2A33B]">
                <Smartphone size={10} /> via Telegram
              </span>
            )}
          </div>
          <p className="max-w-md text-xs leading-relaxed text-[#5C6B7A]">{data.reason}</p>
        </div>

        <div className="min-w-[140px]">
          <div className="mb-1 flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-[#5C6B7A]">
            {soc <= 15 ? <BatteryLow size={13} /> : <Battery size={13} />} Battery SOC
          </div>
          <div className="h-2 w-36 overflow-hidden rounded-full bg-[#161F2A]">
            <div className="h-full rounded-full transition-all duration-700" style={{ width: `${soc}%`, background: socColor }} />
          </div>
          <span className="font-mono text-xs text-[#5C6B7A]">{soc.toFixed(1)}%</span>
        </div>

        <div className="min-w-[180px]">
          <div className="mb-1 text-[11px] uppercase tracking-wider text-[#5C6B7A]">Weather signal</div>
          {w.source === "unavailable" ? (
            <span className="text-xs text-[#5C6B7A]">unavailable — using cached state</span>
          ) : (
            <div className="space-y-1 font-mono text-xs text-[#E7EDF3]">
              <div className="flex items-center gap-1.5"><Cloud size={12} className="text-[#5C6B7A]" /> {w.cloud_cover_pct ?? "—"}% cloud cover</div>
              <div className="flex items-center gap-1.5"><CloudRain size={12} className="text-[#5C6B7A]" /> {w.rain_probability_pct ?? "—"}% rain chance</div>
              <div className="flex items-center gap-1.5"><Sunset size={12} className="text-[#5C6B7A]" /> {w.minutes_to_sunset != null ? `sunset in ${w.minutes_to_sunset}m` : "—"}</div>
            </div>
          )}
        </div>
      </div>
    </Panel>
  );
}

export default function WardlineDashboard() {
  const [mode, setMode] = useState("auto");
  const [apiUrl, setApiUrl] = useState("http://localhost:5000");
  const [connected, setConnected] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [result, setResult] = useState(null);
  const [reading, setReading] = useState(null);
  const [history, setHistory] = useState([]);
  const [manualLog, setManualLog] = useState([]);
  const [errorMsg, setErrorMsg] = useState("");
  const intervalRef = useRef(null);

  const callApi = useCallback(async (payload) => {
    try {
      const res = await fetch(`${apiUrl}/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`API returned ${res.status}`);
      const data = await res.json();
      setConnected(true); setErrorMsg("");
      return data;
    } catch (e) {
      setConnected(false);
      setErrorMsg("Can't reach the API — make sure `python src/api.py` is running.");
      return null;
    }
  }, [apiUrl]);

  const runAutoTick = useCallback(async () => {
    const { reading: r } = randomReading();
    const data = await callApi(r);
    if (data) {
      setReading(r); setResult(data);
      setHistory((h) => [{ fault: data.fault_detected, t: Date.now() }, ...h].slice(0, 40));
    }
  }, [callApi]);

  useEffect(() => {
    if (mode === "auto" && streaming) {
      runAutoTick();
      intervalRef.current = setInterval(runAutoTick, 3000);
      return () => clearInterval(intervalRef.current);
    }
    clearInterval(intervalRef.current);
  }, [mode, streaming, runAutoTick]);

  const runManualTest = async (test) => {
    const { reading: r } = randomReading(test.targetClass);
    const data = await callApi(r);
    setManualLog((log) => [{ id: Date.now(), label: test.label, expected: test.targetClass, result: data, t: new Date().toLocaleTimeString() }, ...log].slice(0, 12));
  };

  const currentFault = result?.fault_detected || "Normal";
  const meta = FAULT_META[currentFault] || FAULT_META["Normal"];
  const probs = result?.all_probabilities || {};

  return (
    <div className="min-h-screen bg-[#070B10] text-[#E7EDF3]" style={{ fontFamily: "'Inter', sans-serif" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
        .font-display { font-family: 'Space Grotesk', sans-serif; }
        .font-mono { font-family: 'JetBrains Mono', monospace; }
      `}</style>

      <header className="border-b border-[#22303E] px-8 py-5">
        <div className="mx-auto flex max-w-6xl items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-[#4C93FF]/20 to-[#F2A33B]/20 text-[#4C93FF]">
              <Sun size={18} strokeWidth={2.5} />
            </div>
            <div>
              <h1 className="font-display text-lg font-semibold leading-none">Wardline</h1>
              <p className="mt-0.5 text-xs text-[#5C6B7A]">Fault diagnosis &amp; control for grid-connected PV microgrids</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2 font-mono text-xs">
              {connected ? <Wifi size={13} className="text-[#34D399]" /> : <WifiOff size={13} className="text-[#5C6B7A]" />}
              <span className={connected ? "text-[#34D399]" : "text-[#5C6B7A]"}>{connected ? "API connected" : "API offline"}</span>
            </div>
            <ModeBreaker mode={mode} setMode={setMode} />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-8 py-8">
        <div className="mb-6 flex items-center gap-3">
          <input value={apiUrl} onChange={(e) => setApiUrl(e.target.value)}
            className="flex-1 rounded-lg border border-[#22303E] bg-[#0E151D] px-4 py-2.5 font-mono text-sm text-[#E7EDF3] outline-none focus:border-[#4C93FF]"
            placeholder="http://localhost:5000" />
          {mode === "auto" ? (
            <button onClick={() => setStreaming((s) => !s)}
              className="flex items-center gap-2 rounded-lg px-5 py-2.5 text-sm font-semibold text-[#070B10] transition-colors"
              style={{ background: streaming ? "#EF4A56" : "#4C93FF" }}>
              <Zap size={14} /> {streaming ? "Stop stream" : "Start live stream"}
            </button>
          ) : (
            <span className="rounded-lg border border-[#22303E] px-4 py-2.5 font-mono text-xs text-[#5C6B7A]">manual mode — trigger tests below</span>
          )}
        </div>

        {errorMsg && (
          <div className="mb-6 flex items-center gap-2 rounded-lg border border-[#EF4A56]/30 bg-[#EF4A56]/10 px-4 py-3 text-sm text-[#EF4A56]">
            <AlertTriangle size={15} /> {errorMsg}
          </div>
        )}

        {/* Signature: live power flow diagram */}
        <Panel title="System Single-Line Diagram" className="mb-5">
          <PowerFlowDiagram faultNode={meta.node} active={streaming || mode === "manual"} />
        </Panel>

        {/* Automation engine — reflects agent.py running independently in the background */}
        <div className="mb-5">
          <AutomationStatePanel apiUrl={apiUrl} />
        </div>

        {mode === "auto" ? (
          <div className="grid grid-cols-3 gap-5">
            <Panel title="Fault Diagnosis">
              {result ? (
                <>
                  <div className="mb-1 flex items-center gap-2">
                    {currentFault === "Normal" ? <CheckCircle2 size={18} style={{ color: meta.color }} /> : <AlertTriangle size={18} style={{ color: meta.color }} />}
                    <span className="font-display text-xl font-semibold" style={{ color: meta.color }}>{currentFault}</span>
                  </div>
                  <p className="mb-4 font-mono text-xs text-[#5C6B7A]">confidence {result.confidence_pct?.toFixed(1)}%</p>
                  <div className="space-y-0.5">
                    {CLASS_NAMES.map((c) => (
                      <ConfidenceBar key={c} label={c} pct={Math.round(probs[c] || 0)} active={c === currentFault} />
                    ))}
                  </div>
                </>
              ) : <p className="text-sm text-[#5C6B7A]">Start the live stream to see diagnosis.</p>}
            </Panel>

            <Panel title="Sensor Readout">
              {reading ? (
                <div className="grid grid-cols-2 gap-x-4 gap-y-2.5 font-mono text-sm">
                  {Object.entries(reading).map(([k, v]) => (
                    <div key={k} className="flex items-baseline justify-between border-b border-[#161F2A] pb-1.5">
                      <span className="text-[#5C6B7A]">{k}</span><span className="text-[#E7EDF3]">{v.toFixed(2)}</span>
                    </div>
                  ))}
                </div>
              ) : <p className="text-sm text-[#5C6B7A]">No reading yet.</p>}
            </Panel>

            <Panel title="Recent Fault History">
              {history.length ? (
                <div className="flex flex-wrap gap-1.5">
                  {history.map((h, i) => (
                    <div key={i} title={h.fault} className="h-5 w-5 rounded-sm" style={{ background: (FAULT_META[h.fault] || FAULT_META.Normal).color }} />
                  ))}
                </div>
              ) : <p className="text-sm text-[#5C6B7A]">No readings logged yet.</p>}
              <p className="mt-4 font-mono text-xs text-[#5C6B7A]">{history.length} readings this session</p>
            </Panel>
          </div>
        ) : (
          <div className="grid grid-cols-3 gap-5">
            <Panel title="Manual Fault Injection">
              <p className="mb-4 text-xs leading-relaxed text-[#5C6B7A]">Send a crafted reading straight to the model — no need to wait for a real fault to test the pipeline.</p>
              <div className="space-y-2">
                {MANUAL_TESTS.map((t) => (
                  <button key={t.id} onClick={() => runManualTest(t)}
                    className="group flex w-full items-center justify-between rounded-lg border border-[#22303E] bg-[#070B10] px-4 py-3 text-left transition-colors hover:border-[#F2A33B]">
                    <div>
                      <div className="text-sm font-semibold text-[#E7EDF3]">{t.label}</div>
                      <div className="mt-0.5 text-xs text-[#5C6B7A]">{t.desc}</div>
                    </div>
                    <Send size={14} className="text-[#F2A33B] opacity-0 transition-opacity group-hover:opacity-100" />
                  </button>
                ))}
              </div>
            </Panel>

            <Panel title="Test Result" className="col-span-2">
              {manualLog.length === 0 ? (
                <p className="text-sm text-[#5C6B7A]">Run a test on the left to see the model's live response here.</p>
              ) : (
                <div className="space-y-3">
                  {manualLog.map((entry) => {
                    const f = entry.result?.fault_detected;
                    const m = FAULT_META[f] || FAULT_META.Normal;
                    const matched = f === entry.expected;
                    return (
                      <div key={entry.id} className="flex items-center gap-4 rounded-lg border border-[#22303E] bg-[#070B10] px-4 py-3">
                        <span className="w-16 shrink-0 font-mono text-xs text-[#5C6B7A]">{entry.t}</span>
                        <ChevronRight size={13} className="shrink-0 text-[#5C6B7A]" />
                        <span className="w-32 shrink-0 text-sm text-[#E7EDF3]">{entry.label}</span>
                        {entry.result ? (
                          <>
                            <span className="flex items-center gap-1.5 text-sm font-semibold" style={{ color: m.color }}>
                              <span className="h-2 w-2 rounded-full" style={{ background: m.color }} />{f}
                            </span>
                            <span className="font-mono text-xs" style={{ color: matched ? "#34D399" : "#EF4A56" }}>
                              {matched ? "✓ matched" : "✗ mismatch"}
                            </span>
                            <span className="ml-auto font-mono text-xs text-[#5C6B7A]">{entry.result.confidence_pct?.toFixed(1)}% conf</span>
                          </>
                        ) : <span className="text-xs text-[#EF4A56]">no response — is api.py running?</span>}
                      </div>
                    );
                  })}
                </div>
              )}
            </Panel>
          </div>
        )}

        <div className="mt-8 flex items-start gap-3 rounded-lg border border-[#22303E] bg-[#0E151D]/50 px-5 py-4">
          <Power size={15} className="mt-0.5 shrink-0 text-[#5C6B7A]" />
          <p className="text-xs leading-relaxed text-[#5C6B7A]">
            Fault detection, live weather, battery simulation, and automatic state-switching (Grid-Tied / Battery-Priority
            / Islanded / Curtailed) are all real and running — driven by <code className="text-[#F2A33B]">src/agent.py</code> in
            the background. The one remaining gap: physical relay actuation. There's no hardware wired in yet, so a state
            change is decided, logged, and shown here, but doesn't yet flip a real switch.
          </p>
        </div>
      </main>
    </div>
  );
}
