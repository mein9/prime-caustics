import json
import math
import os
import time
import numpy as np
import mpmath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LightSource

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(REPO_ROOT, "assets")
ZEROS_CACHE = os.path.join(REPO_ROOT, "riemann_zeros_250.npy")

def get_zeros(K: int = 250) -> np.ndarray:
    if os.path.exists(ZEROS_CACHE):
        arr = np.load(ZEROS_CACHE)
        if len(arr) >= K:
            return arr[:K]
    t0 = time.time()
    mpmath.mp.dps = 12
    print(f"Computing first {K} Riemann zeta zeros...")
    arr = np.array([float(mpmath.zetazero(k).imag) for k in range(1, K + 1)], dtype=np.float64)
    np.save(ZEROS_CACHE, arr)
    print(f"Computed & cached {K} zeros in {time.time() - t0:.2f}s")
    return arr

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True

def build_webgl_html(x_vals: np.ndarray, k_vals: np.ndarray, Z: np.ndarray, primes: list[int], out_html: str):
    # Quantize Z smoothly to float32 -> base64 for compact, instant-loading zero-dependency HTML
    import base64
    nx = len(x_vals)
    nk = len(k_vals)
    z_f32 = Z.astype(np.float32)  # shape (nk, nx)
    z_b64 = base64.b64encode(z_f32.tobytes()).decode("ascii")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
<title>Prime Wave Interference — 3D Caustic Surface</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden; overscroll-behavior: none;
    background: #070912; color: #e6ecff;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    user-select: none; -webkit-user-select: none;
  }}
  canvas {{ display: block; width: 100vw; height: 100vh; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  #hud {{
    position: fixed; top: max(12px, env(safe-area-inset-top)); left: max(12px, env(safe-area-inset-left)); z-index: 10;
    background: rgba(11, 14, 28, 0.84); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(157, 92, 255, 0.45); border-radius: 10px;
    padding: 12px 14px; width: min(300px, calc(100vw - 24px));
    box-shadow: 0 0 28px rgba(0, 240, 255, 0.12);
    max-height: calc(100vh - 24px); overflow-y: auto;
  }}
  #hud.collapsed {{ width: auto; padding: 8px 12px; overflow: visible; }}
  #hud.collapsed #hudBody {{ display: none; }}
  .hud-head {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}
  h1 {{ font-size: 12px; letter-spacing: 0.08em; color: #00f0ff; white-space: nowrap; }}
  #bToggle {{
    padding: 4px 9px; font-size: 11px; min-height: 28px;
    background: rgba(0, 240, 255, 0.12); border-color: rgba(0, 240, 255, 0.45);
  }}
  #hudBody {{ margin-top: 8px; }}
  .sub {{ font-size: 11px; color: #8c98c6; margin-bottom: 11px; line-height: 1.4; }}
  .row {{ margin-bottom: 10px; }}
  .row label {{ display: flex; justify-content: space-between; font-size: 11px; color: #cdd6f4; margin-bottom: 4px; }}
  .row label span {{ color: #ff2bd6; }}
  input[type=range] {{ width: 100%; accent-color: #00f0ff; cursor: pointer; height: 22px; }}
  .btns {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }}
  button {{
    background: rgba(24, 30, 58, 0.9); color: #d8e2ff;
    border: 1px solid rgba(0, 240, 255, 0.35); border-radius: 6px;
    padding: 8px 8px; font-size: 11px; font-family: inherit; cursor: pointer;
    transition: all 0.15s ease; touch-action: manipulation;
  }}
  button:hover {{ background: rgba(0, 240, 255, 0.18); border-color: #00f0ff; color: #fff; }}
  button.active {{ background: rgba(255, 43, 214, 0.28); border-color: #ff2bd6; color: #fff; }}
  #labels {{ position: fixed; inset: 0; pointer-events: none; overflow: hidden; }}
  .plabel {{
    position: absolute; transform: translate(-50%, -50%);
    font-size: 11px; font-weight: 700; color: #00f0ff;
    text-shadow: 0 0 8px #000, 0 0 4px #000;
    white-space: nowrap;
  }}
  #hint {{
    position: fixed; bottom: max(10px, env(safe-area-inset-bottom)); left: 50%; transform: translateX(-50%);
    background: rgba(11, 14, 28, 0.76); border: 1px solid rgba(157, 92, 255, 0.3);
    border-radius: 999px; padding: 6px 14px; font-size: 11px; color: #9aa7d6;
    pointer-events: none; max-width: calc(100vw - 24px); text-align: center;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  @media (max-width: 680px) {{
    button {{ padding: 10px 8px; font-size: 12px; }}
    .plabel {{ font-size: 10px; }}
    #hint {{ font-size: 10px; padding: 5px 11px; }}
  }}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="labels"></div>
<div id="hud">
  <div class="hud-head">
    <h1>PRIME 3D CAUSTICS</h1>
    <button id="bToggle" onclick="toggleHud()">Hide</button>
  </div>
  <div id="hudBody">
    <div class="sub">H(x, K) = −(√x / K) Σ cos(γₖ ln x)<br>1-finger / drag: orbit • Pinch / scroll: zoom • 2-finger / right-drag: pan</div>

    <div class="row">
      <label>Height Scale <span id="vH">0.48</span></label>
      <input id="sH" type="range" min="0.05" max="1.40" step="0.01" value="0.48" />
    </div>
    <div class="row">
      <label>Shadow / Caustic Boost <span id="vC">2.4</span></label>
      <input id="sC" type="range" min="0.5" max="6.0" step="0.1" value="2.4" />
    </div>
    <div class="row">
      <label>Wave Cutoff K <span id="vK">250</span></label>
      <input id="sK" type="range" min="4" max="250" step="1" value="250" />
    </div>
    <div class="row">
      <label>Grid Overlay <span id="vG">0.28</span></label>
      <input id="sG" type="range" min="0.0" max="1.0" step="0.02" value="0.28" />
    </div>

    <div class="btns">
      <button onclick="setCam('canyon')">Canyon Flyover</button>
      <button onclick="setCam('twins')">Twin Primes</button>
      <button onclick="setCam('caustics')">Shadow Caustics</button>
      <button onclick="setCam('top')">Top-Down Map</button>
      <button id="bAnim" onclick="toggleAnim()">Play K-Sweep</button>
      <button id="bNeg" onclick="toggleInvert()">Invert Shadows</button>
    </div>
  </div>
</div>
<div id="hint">1-finger orbit • Pinch zoom • 2-finger pan</div>

<script>
const NX = {nx};
const NK = {nk};
const X_MIN = {float(x_vals[0])};
const X_MAX = {float(x_vals[-1])};
const K_MIN = {float(k_vals[0])};
const K_MAX = {float(k_vals[-1])};
const PRIMES = {json.dumps(primes)};

// Decode float32 heightmap
const rawStr = atob("{z_b64}");
const rawBytes = new Uint8Array(rawStr.length);
for (let i = 0; i < rawStr.length; i++) rawBytes[i] = rawStr.charCodeAt(i);
const Z_DATA = new Float32Array(rawBytes.buffer);

const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl2", {{ antialias: true }});
if (!gl) alert("WebGL2 required");

const vsSrc = `#version 300 es
precision highp float;
in vec2 aGrid;       // (ix, ik) in [0..1]
in float aVal;       // raw interference value
in vec2 aGrad;       // (dZ/dx, dZ/dk) approx
uniform mat4 uMVP;
uniform float uHeightScale;
uniform float uContrast;
uniform float uKFrac;
uniform float uInvert;
out float vVal;
out float vDisp;
out vec2 vUV;
out vec3 vNormal;
out vec3 vWorld;

float shape(float v) {{
  float s = v * uInvert;
  return asinh(s * uContrast) / asinh(uContrast);
}}

void main() {{
  float gx = aGrid.x;
  float gk = aGrid.y;
  vUV = aGrid;
  vVal = aVal * uInvert;

  // Clip waves above K slider smoothly
  float isActive = step(gk, uKFrac + 0.001);
  float s = aVal * uInvert * uContrast;
  float h = shape(aVal) * uHeightScale * isActive;
  vDisp = shape(aVal);

  // World coordinates: X in [-2.4, 2.4], Z (depth=K) in [-1.5, 1.5], Y = height
  float wx = (gx - 0.5) * 4.8;
  float wz = (0.5 - gk) * 3.0;
  float wy = h;
  vWorld = vec3(wx, wy, wz);

  // Approximate normal from finite-difference gradient
  float dShape = (uContrast / sqrt(1.0 + s * s)) / asinh(uContrast);
  float dHx = aGrad.x * uInvert * dShape * uHeightScale * isActive;
  float dHz = -aGrad.y * uInvert * dShape * uHeightScale * isActive;
  vNormal = normalize(vec3(-dHx, 1.0, -dHz));

  gl_Position = uMVP * vec4(wx, wy, wz, 1.0);
}}
`;

const fsSrc = `#version 300 es
precision highp float;
in float vVal;
in float vDisp;
in vec2 vUV;
in vec3 vNormal;
in vec3 vWorld;
uniform float uKFrac;
uniform float uGrid;
uniform vec3 uCamPos;
out vec4 fragColor;

vec3 palette(float t) {{
  // t in [-1, 1]: deep shadow indigo -> magenta -> cyan -> blazing white
  vec3 cNeg2 = vec3(0.03, 0.04, 0.11);
  vec3 cNeg1 = vec3(0.14, 0.07, 0.34);
  vec3 cZero = vec3(0.09, 0.11, 0.24);
  vec3 cPos1 = vec3(0.76, 0.16, 0.72);
  vec3 cPos2 = vec3(0.00, 0.92, 1.00);
  vec3 cPos3 = vec3(0.95, 0.99, 1.00);

  if (t < -0.35) return mix(cNeg2, cNeg1, smoothstep(-1.0, -0.35, t));
  if (t < 0.05)  return mix(cNeg1, cZero, smoothstep(-0.35, 0.05, t));
  if (t < 0.42)  return mix(cZero, cPos1, smoothstep(0.05, 0.42, t));
  if (t < 0.78)  return mix(cPos1, cPos2, smoothstep(0.42, 0.78, t));
  return mix(cPos2, cPos3, smoothstep(0.78, 1.15, t));
}}

void main() {{
  if (vUV.y > uKFrac + 0.002) discard;

  vec3 N = normalize(vNormal);
  vec3 L1 = normalize(vec3(0.55, 0.85, 0.45));
  vec3 L2 = normalize(vec3(-0.7, 0.45, -0.5));
  vec3 V = normalize(uCamPos - vWorld);

  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  vec3 H1 = normalize(L1 + V);
  float spec = pow(max(dot(N, H1), 0.0), 42.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  vec3 base = palette(vDisp);
  // Subtle caustic ridge lighting so shadow ripples pop in 3D!
  vec3 col = base * (0.34 + 0.72 * diff1 + 0.28 * diff2)
           + vec3(0.45, 0.85, 1.0) * spec * 0.42
           + vec3(0.65, 0.20, 0.95) * rim * 0.22;

  // Sci-fi holographic grid overlay
  if (uGrid > 0.001) {{
    float gx = abs(fract(vUV.x * 63.0 + 0.5) - 0.5) / fwidth(vUV.x * 63.0);
    float gk = abs(fract(vUV.y * 25.0 + 0.5) - 0.5) / fwidth(vUV.y * 25.0);
    float line = 1.0 - min(min(gx, gk), 1.0);
    col = mix(col, vec3(0.30, 0.85, 1.0), line * uGrid * 0.45);
  }}

  // Bright leading edge at active K slice
  float edge = smoothstep(0.012, 0.0, abs(vUV.y - uKFrac));
  col += vec3(0.0, 0.95, 1.0) * edge * 0.45;

  fragColor = vec4(col, 1.0);
}}
`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);

// Build vertex buffer: [gx, gk, val, dZdx, dZdk]
const numVerts = NX * NK;
const verts = new Float32Array(numVerts * 5);
const dxWorld = 4.8 / (NX - 1);
const dkWorld = 3.0 / (NK - 1);
for (let ik = 0; ik < NK; ik++) {{
  const gk = ik / (NK - 1);
  for (let ix = 0; ix < NX; ix++) {{
    const gx = ix / (NX - 1);
    const idx = ik * NX + ix;
    const val = Z_DATA[idx];
    const xl = Z_DATA[ik * NX + Math.max(0, ix - 1)];
    const xr = Z_DATA[ik * NX + Math.min(NX - 1, ix + 1)];
    const kd = Z_DATA[Math.max(0, ik - 1) * NX + ix];
    const ku = Z_DATA[Math.min(NK - 1, ik + 1) * NX + ix];
    const dZdx = (xr - xl) / (2 * dxWorld);
    const dZdk = (ku - kd) / (2 * dkWorld);
    const o = idx * 5;
    verts[o] = gx; verts[o + 1] = gk; verts[o + 2] = val; verts[o + 3] = dZdx; verts[o + 4] = dZdk;
  }}
}}

// Build triangle indices
const indices = new Uint32Array((NX - 1) * (NK - 1) * 6);
let p = 0;
for (let ik = 0; ik < NK - 1; ik++) {{
  for (let ix = 0; ix < NX - 1; ix++) {{
    const a = ik * NX + ix;
    const b = a + 1;
    const c = a + NX;
    const d = c + 1;
    indices[p++] = a; indices[p++] = b; indices[p++] = c;
    indices[p++] = b; indices[p++] = d; indices[p++] = c;
  }}
}}

const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
const vbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

const ibo = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

const stride = 5 * 4;
const locGrid = gl.getAttribLocation(prog, "aGrid");
gl.enableVertexAttribArray(locGrid);
gl.vertexAttribPointer(locGrid, 2, gl.FLOAT, false, stride, 0);

const locVal = gl.getAttribLocation(prog, "aVal");
gl.enableVertexAttribArray(locVal);
gl.vertexAttribPointer(locVal, 1, gl.FLOAT, false, stride, 2 * 4);

const locGrad = gl.getAttribLocation(prog, "aGrad");
gl.enableVertexAttribArray(locGrad);
gl.vertexAttribPointer(locGrad, 2, gl.FLOAT, false, stride, 3 * 4);

const uMVP = gl.getUniformLocation(prog, "uMVP");
const uHeightScale = gl.getUniformLocation(prog, "uHeightScale");
const uContrast = gl.getUniformLocation(prog, "uContrast");
const uKFrac = gl.getUniformLocation(prog, "uKFrac");
const uGrid = gl.getUniformLocation(prog, "uGrid");
const uCamPos = gl.getUniformLocation(prog, "uCamPos");
const uInvert = gl.getUniformLocation(prog, "uInvert");

// Minimal 4x4 matrix math
function perspective(fovy, aspect, near, far) {{
  const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}}
function lookAt(eye, center, up) {{
  let zx = eye[0]-center[0], zy = eye[1]-center[1], zz = eye[2]-center[2];
  let zl = Math.hypot(zx, zy, zz); zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz); xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
    -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
    -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
    1
  ]);
}}
function mul4(a, b) {{
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}}
function project(mvp, p3, w, h) {{
  const x = mvp[0]*p3[0] + mvp[4]*p3[1] + mvp[8]*p3[2] + mvp[12];
  const y = mvp[1]*p3[0] + mvp[5]*p3[1] + mvp[9]*p3[2] + mvp[13];
  const z = mvp[2]*p3[0] + mvp[6]*p3[1] + mvp[10]*p3[2] + mvp[14];
  const ww = mvp[3]*p3[0] + mvp[7]*p3[1] + mvp[11]*p3[2] + mvp[15];
  if (ww <= 0.05) return null;
  const nx = x / ww, ny = y / ww, nz = z / ww;
  if (nz < -1 || nz > 1) return null;
  return [(nx * 0.5 + 0.5) * w, (0.5 - ny * 0.5) * h];
}}

// Orbit camera state (pull back slightly on portrait phones so full ridge fits)
const isPortrait = () => window.innerHeight > window.innerWidth;
let yaw = -0.25, pitch = 0.56, dist = isPortrait() ? 6.4 : 4.5, target = [0.0, 0.15, 0.0];
let invert = 1.0, animating = false;

const hudEl = document.getElementById("hud");
const bToggle = document.getElementById("bToggle");
window.toggleHud = function(forceCollapse) {{
  const collapse = typeof forceCollapse === "boolean" ? forceCollapse : !hudEl.classList.contains("collapsed");
  hudEl.classList.toggle("collapsed", collapse);
  bToggle.textContent = collapse ? "Controls" : "Hide";
}};
// Start collapsed on narrow phone screens so 3D surface fills the display
if (window.innerWidth <= 680) {{
  window.toggleHud(true);
}}

window.setCam = function(mode) {{
  const kZoom = isPortrait() ? 1.42 : 1.0;
  if (mode === "canyon") {{ yaw = -0.25; pitch = 0.52; dist = 4.3 * kZoom; target = [0.0, 0.15, 0.0]; }}
  else if (mode === "twins") {{ yaw = 0.12; pitch = 0.38; dist = 2.1 * kZoom; target = [0.45, 0.15, 0.45]; }}
  else if (mode === "caustics") {{ yaw = 0.02; pitch = 0.24; dist = 3.2 * kZoom; target = [-0.1, 0.05, 0.25]; document.getElementById("sC").value = "4.8"; }}
  else if (mode === "top") {{ yaw = 0.0; pitch = 1.48; dist = 4.4 * kZoom; target = [0.0, 0.0, 0.0]; }}
  syncUI();
}};
window.toggleAnim = function() {{
  animating = !animating;
  document.getElementById("bAnim").classList.toggle("active", animating);
  if (animating && Number(document.getElementById("sK").value) >= 248) {{
    document.getElementById("sK").value = "6";
  }}
}};
window.toggleInvert = function() {{
  invert = -invert;
  document.getElementById("bNeg").classList.toggle("active", invert < 0);
}};

function applyPan(dx, dy) {{
  const s = dist * 0.0015;
  const rx = Math.cos(yaw), rz = -Math.sin(yaw);
  target[0] -= dx * s * rx;
  target[2] -= dx * s * rz;
  target[1] += dy * s;
}}
function applyOrbit(dx, dy, sens) {{
  yaw -= dx * sens;
  pitch = Math.max(0.02, Math.min(1.52, pitch + dy * sens));
}}

// Mouse interaction
let dragging = false, panMode = false, lx = 0, ly = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => {{
  dragging = true; panMode = (e.button === 2 || e.shiftKey); lx = e.clientX; ly = e.clientY;
}});
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  const dx = e.clientX - lx, dy = e.clientY - ly;
  lx = e.clientX; ly = e.clientY;
  if (panMode) applyPan(dx, dy);
  else applyOrbit(dx, dy, 0.006);
}});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  dist = Math.max(0.8, Math.min(12.0, dist * Math.exp(e.deltaY * 0.001)));
}}, {{ passive: false }});

// Touch interaction: 1-finger orbit, 2-finger pinch zoom + pan, double-tap reset
let touchMode = 0; // 0=none, 1=orbit, 2=pinch+pan
let tLastX = 0, tLastY = 0, tLastDist = 0, lastTapTime = 0;
function touchMid(t0, t1) {{
  return [(t0.clientX + t1.clientX) * 0.5, (t0.clientY + t1.clientY) * 0.5];
}}
function touchDist(t0, t1) {{
  return Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
}}
canvas.addEventListener("touchstart", e => {{
  e.preventDefault();
  if (e.touches.length === 1) {{
    const now = performance.now();
    if (now - lastTapTime < 280) {{
      window.setCam("canyon");
      lastTapTime = 0;
    }} else {{
      lastTapTime = now;
    }}
    touchMode = 1;
    tLastX = e.touches[0].clientX;
    tLastY = e.touches[0].clientY;
  }} else if (e.touches.length >= 2) {{
    touchMode = 2;
    const [mx, my] = touchMid(e.touches[0], e.touches[1]);
    tLastX = mx; tLastY = my;
    tLastDist = Math.max(10, touchDist(e.touches[0], e.touches[1]));
  }}
}}, {{ passive: false }});

canvas.addEventListener("touchmove", e => {{
  e.preventDefault();
  if (e.touches.length === 1 && touchMode === 1) {{
    const x = e.touches[0].clientX, y = e.touches[0].clientY;
    applyOrbit(x - tLastX, y - tLastY, 0.0075);
    tLastX = x; tLastY = y;
  }} else if (e.touches.length >= 2) {{
    const [mx, my] = touchMid(e.touches[0], e.touches[1]);
    const d = Math.max(10, touchDist(e.touches[0], e.touches[1]));
    if (touchMode === 2) {{
      applyPan(mx - tLastX, my - tLastY);
      const scale = tLastDist / d;
      dist = Math.max(0.8, Math.min(12.0, dist * scale));
    }}
    touchMode = 2;
    tLastX = mx; tLastY = my; tLastDist = d;
  }}
}}, {{ passive: false }});

canvas.addEventListener("touchend", e => {{
  if (e.touches.length === 1) {{
    touchMode = 1;
    tLastX = e.touches[0].clientX;
    tLastY = e.touches[0].clientY;
  }} else if (e.touches.length === 0) {{
    touchMode = 0;
  }}
}});
canvas.addEventListener("touchcancel", () => {{ touchMode = 0; }});

const sH = document.getElementById("sH"), sC = document.getElementById("sC"),
      sK = document.getElementById("sK"), sG = document.getElementById("sG");
function syncUI() {{
  document.getElementById("vH").textContent = Number(sH.value).toFixed(2);
  document.getElementById("vC").textContent = Number(sC.value).toFixed(1);
  document.getElementById("vK").textContent = sK.value;
  document.getElementById("vG").textContent = Number(sG.value).toFixed(2);
}}
[sH, sC, sK, sG].forEach(el => el.addEventListener("input", syncUI));
syncUI();

// Create prime number DOM labels
const labelContainer = document.getElementById("labels");
const labelNodes = PRIMES.map(pr => {{
  const d = document.createElement("div");
  d.className = "plabel";
  d.textContent = pr;
  labelContainer.appendChild(d);
  return {{ pr, el: d }};
}});

function resize() {{
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
}}
window.addEventListener("resize", resize);
resize();

gl.enable(gl.DEPTH_TEST);

function frame() {{
  if (animating) {{
    let k = Number(sK.value) + 1;
    if (k > 250) k = 4;
    sK.value = String(k);
    syncUI();
  }}

  gl.clearColor(0.028, 0.036, 0.072, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[1] + dist * Math.sin(pitch),
    target[2] + dist * Math.cos(pitch) * Math.cos(yaw)
  ];
  const P = perspective(Math.PI / 4, canvas.width / canvas.height, 0.05, 50.0);
  const V = lookAt(eye, target, [0, 1, 0]);
  const MVP = mul4(P, V);

  const kFrac = (Number(sK.value) - K_MIN) / (K_MAX - K_MIN);
  gl.uniformMatrix4fv(uMVP, false, MVP);
  gl.uniform1f(uHeightScale, Number(sH.value));
  gl.uniform1f(uContrast, Number(sC.value));
  gl.uniform1f(uKFrac, kFrac);
  gl.uniform1f(uGrid, Number(sG.value));
  gl.uniform3fv(uCamPos, eye);
  gl.uniform1f(uInvert, invert);

  gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);

  // Update 3D projected prime labels along the back edge (K = active K)
  const w = window.innerWidth, h = window.innerHeight;
  const hudRect = hudEl.getBoundingClientRect();
  const wz = (0.5 - kFrac) * 3.0 - 0.14;
  for (const item of labelNodes) {{
    const gx = (item.pr - X_MIN) / (X_MAX - X_MIN);
    const wx = (gx - 0.5) * 4.8;
    const pt = project(MVP, [wx, 0.12, wz], w, h);
    const underHud = pt && pt[0] >= hudRect.left - 8 && pt[0] <= hudRect.right + 8 &&
                           pt[1] >= hudRect.top - 8 && pt[1] <= hudRect.bottom + 8;
    if (pt && !underHud && pt[0] > 8 && pt[0] < w - 8 && pt[1] > 8 && pt[1] < h - 32) {{
      item.el.style.display = "block";
      item.el.style.left = pt[0] + "px";
      item.el.style.top = pt[1] + "px";
    }} else {{
      item.el.style.display = "none";
    }}
  }}

  requestAnimationFrame(frame);
}}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""
    with open(out_html, "w") as f:
        f.write(html)
    print(f"Saved interactive WebGL viewer: {out_html}")

def main():
    K_max = 250
    gammas = get_zeros(K_max)

    # High-res 3D grid: x in [1.5, 65.5], K in [2, 250]
    nx = 520
    nk = 160
    x_vals = np.linspace(1.5, 65.5, nx)
    k_indices = np.unique(np.round(np.linspace(2, K_max, nk)).astype(int))
    nk = len(k_indices)
    u_vals = np.log(x_vals)

    # Compute pure cosine interference waves -cos(gamma_k * ln x)
    waves = -np.cos(np.outer(gammas, u_vals))  # (K_max, nx)
    cum = np.cumsum(waves, axis=0)             # (K_max, nx)

    # Sample at k_indices -> Z[ik, ix] = (sqrt(x) / K) * sum_{k=1..K} (-cos(gamma_k * ln x))
    Z = (cum[k_indices - 1] / k_indices[:, None]) * np.sqrt(x_vals)[None, :]

    primes_65 = [n for n in range(2, 66) if is_prime(n)]

    # 1. Build interactive WebGL 3D viewer
    out_html = os.path.join(REPO_ROOT, "index.html")
    build_webgl_html(x_vals, k_indices.astype(float), Z, primes_65, out_html)

    # 2. Build static dual-angle high-res 3D render PNG
    # Soft asinh compression brings out BOTH tall prime ridges AND subtle caustic shadow valleys
    Z_vis = np.arcsinh(Z * 2.8) / np.arcsinh(2.8)
    X_mesh, K_mesh = np.meshgrid(x_vals, k_indices)

    bg = "#0b0d17"
    text_col = "#e6ecff"
    dim_col = "#7e8ab8"
    cyan = "#00f0ff"

    cmap_3d = LinearSegmentedColormap.from_list(
        "prime_3d",
        ["#070914", "#1b0e42", "#161a38", "#b924b0", "#00ecff", "#ffffff"]
    )
    ls = LightSource(azdeg=315, altdeg=42)
    rgb = ls.shade(Z_vis, cmap=cmap_3d, vert_exag=2.4, blend_mode="soft",
                   vmin=np.percentile(Z_vis, 3), vmax=np.percentile(Z_vis, 99.6))

    fig = plt.figure(figsize=(16, 9.2), dpi=160, facecolor=bg)
    fig.suptitle(
        "3D PRIME CONDENSATION SURFACE  •  WAVE INTERFERENCE CAUSTICS  H(x, K) = −(√x / K) Σ cos(γₖ ln x)",
        color=text_col, fontsize=13.5, fontweight="bold", y=0.96, family="monospace"
    )
    fig.text(
        0.5, 0.925,
        "Left: Oblique canyon flyover showing twin-prime bifurcations   |   Right: Low-angle view revealing caustic diffraction shadows",
        ha="center", color=dim_col, fontsize=9.2, family="monospace"
    )

    views = [
        (1, 34, -68, "A. OBLIQUE FLYOVER — PRIME RIDGES CONDENSING AS K = 2 → 250"),
        (2, 18, -112, "B. LOW-ANGLE CAUSTIC VIEW — INTERFERENCE SHADOW CONES"),
    ]
    for pos, elev, azim, title in views:
        ax = fig.add_subplot(1, 2, pos, projection="3d", facecolor=bg)
        ax.plot_surface(
            X_mesh, K_mesh, Z_vis,
            facecolors=rgb, rstride=1, cstride=1,
            linewidth=0, antialiased=True, shade=False
        )
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((2.1, 1.45, 0.65))
        ax.set_xlim(1.5, 65.5)
        ax.set_ylim(2, 250)
        ax.set_zlim(np.min(Z_vis) * 1.1, np.max(Z_vis) * 1.15)
        ax.set_title(title, color=text_col, fontsize=9.8, family="monospace", pad=8)
        ax.set_xlabel("Number line x", color=dim_col, fontsize=8.5, family="monospace", labelpad=8)
        ax.set_ylabel("Waves K", color=dim_col, fontsize=8.5, family="monospace", labelpad=8)
        ax.set_zlabel("Interference", color=dim_col, fontsize=8.5, family="monospace", labelpad=4)
        ax.tick_params(colors=dim_col, labelsize=7.5)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = True
            axis.pane.set_facecolor((0.06, 0.08, 0.14, 0.85))
            axis.pane.set_edgecolor((0.16, 0.20, 0.34, 0.8))
            axis._axinfo["grid"]["color"] = (0.14, 0.18, 0.32, 0.5)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.04)
    out_png = os.path.join(ASSETS_DIR, "prime_3d_surface.png")
    fig.savefig(out_png, facecolor=bg, dpi=160)
    print(f"Saved static 3D render: {out_png}")

if __name__ == "__main__":
    main()
