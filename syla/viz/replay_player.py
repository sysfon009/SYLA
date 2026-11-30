"""Self-contained interactive HTML5 Canvas replay player (Base64 binary buffers, 60 FPS)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict

import numpy as np


def _b64_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def generate_replay_html(
    npz_path: str | Path,
    meta_path: str | Path,
    output_html_path: str | Path,
    title: str = "SYLA-Liquid Spatiotemporal Replay",
) -> Path:
    """Compile telemetry .npz + metadata .json into a standalone local-viewable HTML5 player."""
    data = np.load(npz_path, allow_pickle=False)
    meta: Dict = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    main_grid = data["main_grid"]
    power_grid = data["power_grid"]
    activity_map = data["activity_map"]

    has_plast = "subcell_attn" in data and "subcell_gates" in data and "synapse_map" in data
    subcell_attn = data["subcell_attn"] if has_plast else np.zeros((1, 1, 1, 1), dtype=np.float32)
    subcell_gates = data["subcell_gates"] if has_plast else np.zeros((1, 1), dtype=np.float32)
    synapse_map = data["synapse_map"] if has_plast else np.zeros((1, 1, 1, 1), dtype=np.float32)

    payload = {
        "title": title,
        "meta": meta,
        "has_plasticity": has_plast,
        "wave_scale": float(max(np.abs(main_grid).max(), 1e-4)),
        "act_scale": float(max(activity_map.max(), 1e-4)),
        "syn_scale": float(max(synapse_map.max(), 1e-4)) if has_plast else 1.0,
        "main_b64": _b64_f32(main_grid),
        "power_b64": _b64_f32(power_grid),
        "act_b64": _b64_f32(activity_map),
        "attn_b64": _b64_f32(subcell_attn),
        "gates_b64": _b64_f32(subcell_gates),
        "syn_b64": _b64_f32(synapse_map),
    }
    payload_json = json.dumps(payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  :root {{
    --bg: #0b0e14; --panel: #131823; --border: #252e40; --text: #e6edf3; --muted: #8b949e;
    --accent: #38bdf8; --warn: #f59e0b; --danger: #ef4444; --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  body {{ margin: 0; padding: 18px; background: var(--bg); color: var(--text); }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }}
  h1 {{ font-size: 16px; margin: 0; color: var(--accent); }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; background: var(--panel); border: 1px solid var(--border); padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; }}
  button, select {{ background: #1d2536; color: var(--text); border: 1px solid var(--border); padding: 6px 10px; border-radius: 6px; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  input[type=range] {{ accent-color: var(--accent); }}
  .timeline-wrap {{ flex: 1; min-width: 240px; display: flex; flex-direction: column; gap: 4px; }}
  .markers {{ display: flex; gap: 8px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 12px; }}
  .badge {{ padding: 2px 7px; border-radius: 999px; font-size: 11px; border: 1px solid var(--border); }}
  .badge.ok {{ color: var(--ok); border-color: var(--ok); }}
  .badge.warn {{ color: var(--warn); border-color: var(--warn); }}
  .badge.danger {{ color: var(--danger); border-color: var(--danger); }}
  canvas {{ width: 100%; aspect-ratio: 1 / 1; image-rendering: pixelated; background: #000; border: 1px solid #1f2737; border-radius: 4px; cursor: crosshair; }}
  .inspector {{ margin-top: 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; font-size: 12px; display: flex; flex-wrap: wrap; gap: 18px; }}
  .muted {{ color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="muted" id="metaSummary"></div>
</header>

<div class="controls">
  <button id="playBtn">Play</button>
  <button id="prevBtn">-1</button>
  <button id="nextBtn">+1</button>
  <div class="timeline-wrap">
    <div style="display:flex; justify-content:space-between; font-size:12px;">
      <span>t = <strong id="tLabel">0</strong> / <span id="tMax">0</span></span>
      <span>FPS: <span id="fpsLabel">24</span> <input id="fpsSlider" type="range" min="1" max="60" value="24" style="width:90px; vertical-align:middle;" /></span>
    </div>
    <input id="tSlider" type="range" min="0" max="0" value="0" />
    <div class="markers" id="phaseMarkers"></div>
  </div>
  <label style="font-size:12px;">Channel:
    <select id="chanSelect"></select>
  </label>
  <label style="font-size:12px;">
    <input id="synToggle" type="checkbox" checked /> Synapses
  </label>
</div>

<div class="grid-4">
  <div class="card">
    <div class="card-head"><span>1. Main Wave (S_t)</span><span class="muted">Cyan (-) | Black (0) | Amber (+)</span></div>
    <canvas id="cWave" width="256" height="256"></canvas>
  </div>
  <div class="card">
    <div class="card-head"><span>2. Power Switch (P_t)</span><span id="sparsityBadge" class="badge ok">0.0%</span></div>
    <canvas id="cPower" width="256" height="256"></canvas>
  </div>
  <div class="card">
    <div class="card-head"><span>3. Saturation History (A_t)</span><span class="muted">Black &rarr; Purple &rarr; White</span></div>
    <canvas id="cAct" width="256" height="256"></canvas>
  </div>
  <div class="card">
    <div class="card-head"><span>4. Emergent Sub-Cells &amp; Synapses</span><span id="activeSlotsBadge" class="badge">0 active</span></div>
    <canvas id="cSub" width="256" height="256"></canvas>
  </div>
</div>

<div class="inspector" id="inspectorBox">
  <span>Hover any grid cell to inspect exact values.</span>
</div>

<script>
const PAYLOAD = {payload_json};
function decodeF32(b64) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}}

const T = PAYLOAD.meta.steps;
const C = PAYLOAD.meta.channels;
const G = PAYLOAD.meta.grid_size;
const K = PAYLOAD.meta.num_slots;
const mainArr = decodeF32(PAYLOAD.main_b64);
const powerArr = decodeF32(PAYLOAD.power_b64);
const actArr = decodeF32(PAYLOAD.act_b64);
const attnArr = PAYLOAD.has_plasticity ? decodeF32(PAYLOAD.attn_b64) : null;
const gatesArr = PAYLOAD.has_plasticity ? decodeF32(PAYLOAD.gates_b64) : null;
const synArr = PAYLOAD.has_plasticity ? decodeF32(PAYLOAD.syn_b64) : null;

let curT = 0, playing = false, fps = 24, lastTime = 0, hoverR = -1, hoverC = -1;
const tSlider = document.getElementById("tSlider");
const fpsSlider = document.getElementById("fpsSlider");
const chanSelect = document.getElementById("chanSelect");
const synToggle = document.getElementById("synToggle");
tSlider.max = Math.max(0, T - 1);
document.getElementById("tMax").textContent = Math.max(0, T - 1);

for (let c = 0; c < C; c++) {{
  const opt = document.createElement("option");
  opt.value = String(c); opt.textContent = "c=" + c;
  chanSelect.appendChild(opt);
}}
if (C > 1) {{
  const opt = document.createElement("option");
  opt.value = "mean"; opt.textContent = "Mean (all C)";
  chanSelect.appendChild(opt);
}}

const pm = PAYLOAD.meta.phase_markers || {{}};
document.getElementById("phaseMarkers").innerHTML = Object.entries(pm)
  .map(([k, v]) => `<span><strong>${{k}}</strong>: t=${{v}}</span>`).join(" ");
const phys = PAYLOAD.meta.physics || {{}};
document.getElementById("metaSummary").textContent =
  `T=${{T}} | C=${{C}} | K=${{K}} | c=${{(phys.c ?? 0).toFixed(3)}} | gamma_on=${{(phys.gamma_on ?? 0).toFixed(3)}}`;

function idxGrid(t, c, r, col) {{
  return (((t * C + c) * G + r) * G + col);
}}
function getGridVal(arr, t, r, col) {{
  const sel = chanSelect.value;
  if (sel === "mean") {{
    let s = 0;
    for (let c = 0; c < C; c++) s += arr[idxGrid(t, c, r, col)];
    return s / C;
  }}
  return arr[idxGrid(t, Number(sel), r, col)];
}}

function colorWave(v, scale) {{
  const n = Math.max(-1, Math.min(1, v / scale));
  if (Math.abs(n) < 1e-4) return [0, 0, 0];
  if (n > 0) return [Math.round(255 * n), Math.round(165 * Math.pow(n, 1.15)), Math.round(25 * n)];
  const m = -n;
  return [0, Math.round(220 * m), Math.round(255 * m)];
}}
function colorPower(v) {{
  const n = Math.max(0, Math.min(1, v));
  return [Math.round(20 * n), Math.round(255 * n), Math.round(100 * n)];
}}
function colorAct(v, scale) {{
  const n = Math.max(0, Math.min(1, v / scale));
  if (n < 0.5) {{
    const u = n * 2;
    return [Math.round(130 * u), Math.round(30 * u), Math.round(200 * u)];
  }}
  const u = (n - 0.5) * 2;
  return [Math.round(130 + 125 * u), Math.round(30 + 225 * u), Math.round(200 + 55 * u)];
}}

const cWave = document.getElementById("cWave").getContext("2d");
const cPower = document.getElementById("cPower").getContext("2d");
const cAct = document.getElementById("cAct").getContext("2d");
const cSub = document.getElementById("cSub").getContext("2d");

function drawCellGrid(ctx, colorFn) {{
  const cell = 256 / G;
  for (let r = 0; r < G; r++) {{
    for (let c = 0; c < G; c++) {{
      const [R, Gr, B] = colorFn(r, c);
      ctx.fillStyle = `rgb(${{R}},${{Gr}},${{B}})`;
      ctx.fillRect(c * cell, r * cell, cell, cell);
    }}
  }}
  if (hoverR >= 0 && hoverC >= 0) {{
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(hoverC * cell + 0.5, hoverR * cell + 0.5, cell - 1, cell - 1);
  }}
}}

const slotColors = ["#38bdf8", "#f472b6", "#facc15", "#4ade80", "#fb923c", "#a78bfa", "#2dd4bf", "#f87171"];

function render() {{
  document.getElementById("tLabel").textContent = curT;
  tSlider.value = curT;

  drawCellGrid(cWave, (r, c) => colorWave(getGridVal(mainArr, curT, r, c), PAYLOAD.wave_scale));

  let activeCount = 0;
  drawCellGrid(cPower, (r, c) => {{
    const v = getGridVal(powerArr, curT, r, c);
    if (v > 1e-4) activeCount++;
    return colorPower(v);
  }});
  const spPct = (100 * activeCount / (G * G));
  const spBadge = document.getElementById("sparsityBadge");
  spBadge.textContent = spPct.toFixed(1) + "% active";
  spBadge.className = "badge " + (spPct > 15.5 ? "danger" : spPct > 14.0 ? "warn" : "ok");

  drawCellGrid(cAct, (r, c) => colorAct(getGridVal(actArr, curT, r, c), PAYLOAD.act_scale));

  drawCellGrid(cSub, (r, c) => colorAct(getGridVal(actArr, curT, r, c) * 0.45, PAYLOAD.act_scale));
  const slotBadge = document.getElementById("activeSlotsBadge");
  if (PAYLOAD.has_plasticity) {{
    const cell = 256 / G;
    let activeSlots = 0;
    for (let k = 0; k < K; k++) {{
      const g = gatesArr[curT * K + k];
      if (g <= 0.5) continue;
      activeSlots++;
      const col = slotColors[k % slotColors.length];
      let sumW = 0, comR = 0, comC = 0, maxA = 0;
      const baseOff = (curT * K + k) * G * G;
      for (let r = 0; r < G; r++) {{
        for (let c = 0; c < G; c++) {{
          const a = attnArr[baseOff + r * G + c];
          if (a > maxA) maxA = a;
          sumW += a; comR += r * a; comC += c * a;
        }}
      }}
      comR = sumW > 1e-8 ? comR / sumW : G / 2;
      comC = sumW > 1e-8 ? comC / sumW : G / 2;
      // Contour highlight for high attention cells
      cSub.strokeStyle = col;
      cSub.lineWidth = 1.2;
      for (let r = 0; r < G; r++) {{
        for (let c = 0; c < G; c++) {{
          if (attnArr[baseOff + r * G + c] > maxA * 0.45) {{
            cSub.strokeRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
          }}
        }}
      }}
      // Synapse vectors from slot center of mass to top-weighted cells
      if (synToggle.checked) {{
        const pts = [];
        for (let r = 0; r < G; r++) {{
          for (let c = 0; c < G; c++) {{
            pts.push({{ r, c, w: synArr[baseOff + r * G + c] }});
          }}
        }}
        pts.sort((a, b) => b.w - a.w);
        const topPts = pts.slice(0, 6);
        for (const pt of topPts) {{
          cSub.beginPath();
          cSub.moveTo((comC + 0.5) * cell, (comR + 0.5) * cell);
          cSub.lineTo((pt.c + 0.5) * cell, (pt.r + 0.5) * cell);
          cSub.strokeStyle = col;
          cSub.lineWidth = Math.max(0.6, 3.0 * (pt.w / PAYLOAD.syn_scale));
          cSub.stroke();
        }}
      }}
      cSub.fillStyle = col;
      cSub.beginPath();
      cSub.arc((comC + 0.5) * cell, (comR + 0.5) * cell, 4.5, 0, Math.PI * 2);
      cSub.fill();
    }}
    slotBadge.textContent = `${{activeSlots}} / ${{K}} active`;
    slotBadge.className = "badge " + (activeSlots >= 2 ? "ok" : "warn");
  }} else {{
    slotBadge.textContent = "N/A (no plasticity)";
    cSub.fillStyle = "rgba(255,255,255,0.6)";
    cSub.font = "12px monospace";
    cSub.fillText("Phase 1/2 replay only", 48, 128);
  }}
  updateInspector();
}}

function updateInspector() {{
  const box = document.getElementById("inspectorBox");
  if (hoverR < 0 || hoverC < 0) return;
  const sVal = getGridVal(mainArr, curT, hoverR, hoverC);
  const pVal = getGridVal(powerArr, curT, hoverR, hoverC);
  const aVal = getGridVal(actArr, curT, hoverR, hoverC);
  let subStr = "";
  if (PAYLOAD.has_plasticity) {{
    const activeInfo = [];
    for (let k = 0; k < K; k++) {{
      const g = gatesArr[curT * K + k];
      const w = synArr[(curT * K + k) * G * G + hoverR * G + hoverC];
      if (g > 0.5) activeInfo.push(`slot${{k}}(g=${{g.toFixed(2)}}, |W|=${{w.toFixed(3)}})`);
    }}
    subStr = ` | <strong>Active Sub-Cells:</strong> ${{activeInfo.length ? activeInfo.join(", ") : "none"}}`;
  }}
  box.innerHTML =
    `<span><strong>Cell:</strong> (r${{String(hoverR).padStart(2,"0")}}, c${{String(hoverC).padStart(2,"0")}})</span>` +
    `<span><strong>S_t:</strong> ${{sVal.toExponential(3)}}</span>` +
    `<span><strong>P_t:</strong> ${{pVal.toFixed(3)}}</span>` +
    `<span><strong>A_t:</strong> ${{aVal.toFixed(4)}}</span>` + subStr;
}}

for (const id of ["cWave", "cPower", "cAct", "cSub"]) {{
  const el = document.getElementById(id);
  el.addEventListener("mousemove", (ev) => {{
    const rect = el.getBoundingClientRect();
    hoverC = Math.min(G - 1, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * G)));
    hoverR = Math.min(G - 1, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * G)));
    render();
  }});
  el.addEventListener("mouseleave", () => {{ hoverR = -1; hoverC = -1; render(); }});
}}

document.getElementById("playBtn").onclick = () => {{
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
}};
document.getElementById("prevBtn").onclick = () => {{ curT = (curT - 1 + T) % T; render(); }};
document.getElementById("nextBtn").onclick = () => {{ curT = (curT + 1) % T; render(); }};
tSlider.oninput = (e) => {{ curT = Number(e.target.value); render(); }};
fpsSlider.oninput = (e) => {{ fps = Number(e.target.value); document.getElementById("fpsLabel").textContent = fps; }};
chanSelect.onchange = render;
synToggle.onchange = render;

function loop(ts) {{
  if (playing && ts - lastTime >= 1000 / fps) {{
    curT = (curT + 1) % T;
    lastTime = ts;
    render();
  }}
  requestAnimationFrame(loop);
}}
render();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    out = Path(output_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
