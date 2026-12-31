// maleCnsMain.js — Window Into the Mind v6.0 MaleCNS Brain+VNC 3D Hologram & Live Signal-Flow
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const wrap = document.getElementById('mcns-3d-wrap');
if (wrap) wrap.style.position = 'relative';

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 40);
camera.position.set(0, 0.25, 6.2);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.55;
controls.minDistance = 2.0;
controls.maxDistance = 12.0;

const group = new THREE.Group();
scene.add(group);

const ROLE_COLORS = [
  [0.96, 0.62, 0.04], // 0: Brain amber
  [0.22, 0.74, 0.97], // 1: Optic cyan
  [0.98, 0.44, 0.52], // 2: Neck DN coral
  [0.75, 0.52, 0.99], // 3: VNC/Motor violet
];

function makeGlowTexture() {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 1, 32, 32, 30);
  g.addColorStop(0.0, 'rgba(255,255,255,1.0)');
  g.addColorStop(0.22, 'rgba(255,255,255,0.88)');
  g.addColorStop(0.55, 'rgba(255,255,255,0.22)');
  g.addColorStop(1.0, 'rgba(255,255,255,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const GLOW_TEX = makeGlowTexture();

// Non-blocking overlays (region labels, live spike count, idle hint)
const overlay = document.createElement('div');
overlay.style.cssText = 'position:absolute;inset:0;pointer-events:none;font:600 9.5px/1.2 Consolas,monospace;letter-spacing:.06em;color:rgba(226,232,240,.65);padding:10px 12px;';
overlay.innerHTML = `
  <div style="position:absolute;top:10px;left:12px;color:#38bdf8">OPTIC LOBES</div>
  <div style="position:absolute;top:10px;right:12px;color:#f59e0b">CENTRAL BRAIN</div>
  <div style="position:absolute;bottom:28px;left:12px;color:#fb7185">NECK DNs</div>
  <div style="position:absolute;bottom:28px;right:12px;color:#c084fc">VNC / MOTOR</div>
  <div id="mcns-spike-hud" style="position:absolute;bottom:8px;left:50%;transform:translateX(-50%);background:rgba(15,23,42,.72);border:1px solid rgba(148,163,184,.28);border-radius:999px;padding:2px 10px;color:#e2e8f0;white-space:nowrap;">0 spikes/tick</div>
  <div id="mcns-idle-hint" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:rgba(15,23,42,.78);border:1px dashed rgba(245,158,11,.45);border-radius:8px;padding:6px 12px;color:#fde68a;font-size:10.5px;text-align:center;">Click a stimulus on the left to fire live spikes</div>
`;
wrap.appendChild(overlay);
const spikeHud = document.getElementById('mcns-spike-hud');
const idleHint = document.getElementById('mcns-idle-hint');

let basePos = null;
let baseRole = null;
let colorAttr = null;
let baseColors = null;
let glowArr = null;
let nPts = 0;

// Dedicated bright additive Spike-Flare pool (up to 1,200 active spikes from real m.spikes)
const MAX_FLARES = 1200;
const flarePos = new Float32Array(MAX_FLARES * 3);
const flareCol = new Float32Array(MAX_FLARES * 3);
const flareLife = new Float32Array(MAX_FLARES);
const flareBaseCol = new Float32Array(MAX_FLARES * 3);
let flareHead = 0;
let flarePosAttr = null;
let flareColAttr = null;

// Real-rate-driven 3D Signal-Flow Arcs + traveling pulse beads
const pathways = [];
const liveRates = {
  dnp01_gf: 0, ttmn: 0, pip10: 0, dpr1: 0, wing_steer: 0,
  adn1: 0, t1_leg: 0, pfl3_l: 0, pfl3_r: 0, dna02_l: 0, dna02_r: 0,
};

function makeArcPathway(pStart, pEnd, archVec, colorHex, rateFn) {
  const mid = new THREE.Vector3().addVectors(pStart, pEnd).multiplyScalar(0.5).add(archVec);
  const curve = new THREE.QuadraticBezierCurve3(pStart, mid, pEnd);
  const pts = curve.getPoints(32);
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color: colorHex, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const line = new THREE.Line(geo, mat);
  group.add(line);

  const beads = [];
  for (let i = 0; i < 3; i++) {
    const bMat = new THREE.SpriteMaterial({
      map: GLOW_TEX, color: colorHex, transparent: true, opacity: 0.0, blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const sp = new THREE.Sprite(bMat);
    sp.scale.setScalar(0.22);
    group.add(sp);
    beads.push({ sprite: sp, phase: i / 3 });
  }
  pathways.push({ curve, line, mat, beads, rateFn });
}

function resize() {
  const w = Math.max(100, wrap.clientWidth);
  const h = Math.max(100, wrap.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener('resize', resize);
resize();

function buildBrainCloud(pos3d, roleTag) {
  basePos = pos3d;
  baseRole = roleTag;
  nPts = roleTag.length;

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(pos3d, 3));
  const cols = new Float32Array(nPts * 3);
  baseColors = new Float32Array(nPts * 3);
  glowArr = new Float32Array(nPts);

  const centroids = [0, 1, 2, 3].map(() => new THREE.Vector3());
  const counts = [0, 0, 0, 0];
  for (let i = 0; i < nPts; i++) {
    const rt = roleTag[i] || 0;
    const rc = ROLE_COLORS[rt] || ROLE_COLORS[0];
    baseColors[i * 3] = rc[0] * 0.24;
    baseColors[i * 3 + 1] = rc[1] * 0.24;
    baseColors[i * 3 + 2] = rc[2] * 0.24;
    cols[i * 3] = baseColors[i * 3];
    cols[i * 3 + 1] = baseColors[i * 3 + 1];
    cols[i * 3 + 2] = baseColors[i * 3 + 2];
    if (rt >= 0 && rt < 4) {
      centroids[rt].x += pos3d[i * 3];
      centroids[rt].y += pos3d[i * 3 + 1];
      centroids[rt].z += pos3d[i * 3 + 2];
      counts[rt]++;
    }
  }
  for (let r = 0; r < 4; r++) {
    if (counts[r] > 0) centroids[r].divideScalar(counts[r]);
  }
  colorAttr = new THREE.BufferAttribute(cols, 3);
  geom.setAttribute('color', colorAttr);
  group.add(new THREE.Points(geom, new THREE.PointsMaterial({
    size: 0.056,
    map: GLOW_TEX,
    vertexColors: true,
    transparent: true,
    opacity: 0.72,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  })));

  // Dedicated spike-flare pool (glowing real spikes!)
  const fGeo = new THREE.BufferGeometry();
  flarePosAttr = new THREE.BufferAttribute(flarePos, 3);
  flareColAttr = new THREE.BufferAttribute(flareCol, 3);
  fGeo.setAttribute('position', flarePosAttr);
  fGeo.setAttribute('color', flareColAttr);
  group.add(new THREE.Points(fGeo, new THREE.PointsMaterial({
    size: 0.28,
    map: GLOW_TEX,
    vertexColors: true,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  })));

  // Subtle horizontal neck divider ring
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.75, 0.008, 8, 48),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.22 })
  );
  ring.rotation.x = Math.PI / 2;
  ring.position.y = centroids[2].y;
  group.add(ring);

  // 4 real-rate-driven 3D anatomical signal-flow pathways (0 Hz = completely hidden)
  const cBrain = centroids[0], cOptic = centroids[1], cNeck = centroids[2], cVnc = centroids[3];
  makeArcPathway(cOptic, cVnc, new THREE.Vector3(-0.9, 0.1, 0.55), 0xfb7185, () => Math.max(liveRates.dnp01_gf / 140, liveRates.ttmn / 80));
  makeArcPathway(cBrain, cVnc, new THREE.Vector3(0.75, 0.05, 0.45), 0xf59e0b, () => Math.max(liveRates.pip10 / 40, liveRates.dpr1 / 60, liveRates.wing_steer / 30));
  makeArcPathway(cNeck, cVnc, new THREE.Vector3(-0.55, -0.1, -0.55), 0x34d399, () => Math.max(liveRates.adn1 / 120, liveRates.t1_leg / 20));
  makeArcPathway(cBrain, cNeck, new THREE.Vector3(0.45, 0.25, -0.45), 0x38bdf8, () => Math.max(Math.abs(liveRates.pfl3_r - liveRates.pfl3_l) / 30, Math.abs(liveRates.dna02_r - liveRates.dna02_l) / 30));
}

function pushFlare(id) {
  if (!basePos || !baseRole || id < 0 || id >= nPts) return;
  const k = flareHead;
  flareHead = (flareHead + 1) % MAX_FLARES;
  flarePos[k * 3] = basePos[id * 3];
  flarePos[k * 3 + 1] = basePos[id * 3 + 1];
  flarePos[k * 3 + 2] = basePos[id * 3 + 2];
  const rc = ROLE_COLORS[baseRole[id]] || ROLE_COLORS[0];
  flareBaseCol[k * 3] = Math.min(1, rc[0] * 0.8 + 0.45);
  flareBaseCol[k * 3 + 1] = Math.min(1, rc[1] * 0.8 + 0.45);
  flareBaseCol[k * 3 + 2] = Math.min(1, rc[2] * 0.8 + 0.45);
  flareLife[k] = 1.0;
}

let lastFrame = performance.now();
function animate(ts) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.001, (ts - lastFrame) / 1000));
  lastFrame = ts;
  controls.update();

  if (colorAttr && glowArr) {
    const cols = colorAttr.array;
    let dirty = false;
    for (let i = 0; i < nPts; i++) {
      if (glowArr[i] > 0.01) {
        const g = glowArr[i];
        cols[i * 3] = Math.min(1, baseColors[i * 3] + g * 0.95);
        cols[i * 3 + 1] = Math.min(1, baseColors[i * 3 + 1] + g * 0.95);
        cols[i * 3 + 2] = Math.min(1, baseColors[i * 3 + 2] + g * 0.88);
        glowArr[i] *= 0.86;
        dirty = true;
      }
    }
    if (dirty) colorAttr.needsUpdate = true;
  }

  if (flareColAttr && flarePosAttr) {
    let fDirty = false;
    for (let i = 0; i < MAX_FLARES; i++) {
      if (flareLife[i] > 0.01) {
        const g = flareLife[i];
        flareCol[i * 3] = flareBaseCol[i * 3] * g;
        flareCol[i * 3 + 1] = flareBaseCol[i * 3 + 1] * g;
        flareCol[i * 3 + 2] = flareBaseCol[i * 3 + 2] * g;
        flareLife[i] *= 0.88;
        fDirty = true;
      } else if (flareCol[i * 3] !== 0) {
        flareCol[i * 3] = 0; flareCol[i * 3 + 1] = 0; flareCol[i * 3 + 2] = 0;
        fDirty = true;
      }
    }
    if (fDirty) {
      flareColAttr.needsUpdate = true;
      flarePosAttr.needsUpdate = true;
    }
  }

  for (const pw of pathways) {
    const act = Math.max(0, Math.min(1, pw.rateFn()));
    const on = act > 0.03;
    pw.mat.opacity = on ? (0.14 + 0.62 * act) : 0.0;
    const speed = 0.35 + 1.15 * act;
    for (const b of pw.beads) {
      if (on) {
        b.phase = (b.phase + dt * speed) % 1.0;
        pw.curve.getPoint(b.phase, b.sprite.position);
        b.sprite.material.opacity = 0.35 + 0.65 * act;
        const sc = 0.16 + 0.18 * act;
        b.sprite.scale.set(sc, sc, 1);
      } else {
        b.sprite.material.opacity = 0.0;
      }
    }
  }

  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

// Sparklines
const hist = { gf: [], ttmn: [], pip10: [], dpr1: [], vms: [], wing: [], gdn: [], legs: [] };
function pushH(k, v) {
  const a = hist[k];
  a.push(v);
  if (a.length > 60) a.shift();
}
function drawSpark(id, arr, color, maxV) {
  const c = document.getElementById(id);
  if (!c) return;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (arr.length < 2) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i < arr.length; i++) {
    const x = (i / (arr.length - 1)) * c.width;
    const y = c.height - Math.min(1, Math.max(0, arr[i] / maxV)) * (c.height - 4) - 2;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

const worker = new Worker(new URL('./maleCnsWorker.js', import.meta.url), { type: 'module' });
const setStatus = (t) => { const el = document.getElementById('status-text'); if (el) el.textContent = t; };

worker.onmessage = (ev) => {
  const m = ev.data || {};
  if (m.type === 'ready') {
    buildBrainCloud(m.pos3d, m.roleTag);
    const mb = document.getElementById('mode-badge');
    if (mb) { mb.textContent = `● LIVE MaleCNS (${m.nNeurons.toLocaleString()} N)`; mb.className = 'badge badge-live'; }
    setStatus(`Live MaleCNS v1.0 Brain+VNC running (${m.nNeurons.toLocaleString()} N, ${m.nEdges.toLocaleString()} min_w=1 NT_HYGIENE edges). Click any verified GO circuit!`);
  } else if (m.type === 'tick') {
    const spLen = m.spikes ? m.spikes.length : 0;
    if (glowArr && m.spikes) {
      for (let i = 0; i < spLen; i++) {
        const id = m.spikes[i];
        if (id >= 0 && id < nPts) {
          glowArr[id] = 1.0;
          pushFlare(id);
        }
      }
    }
    const r = m.rates;
    Object.assign(liveRates, r);
    const a = m.active;
    const anyStim = !!(a.court || a.lc10 || a.loom || a.ant || a.eye || a.sugar || a.cxGoal !== null);
    if (spikeHud) spikeHud.textContent = `${spLen.toLocaleString()} spikes/tick`;
    if (idleHint) idleHint.style.display = (anyStim || spLen > 2) ? 'none' : 'block';

    const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setTxt('m-gf', `${r.dnp01_gf.toFixed(1)} Hz`);
    setTxt('m-ttmn', `${r.ttmn.toFixed(1)} Hz`);
    setTxt('m-pip10', `${r.pip10.toFixed(1)} Hz`);
    setTxt('m-dpr1', `${r.dpr1.toFixed(1)} Hz`);
    setTxt('m-vms', `${r.vms11_16.toFixed(1)} Hz`);
    setTxt('m-wing', `${r.wing_steer.toFixed(1)} Hz`);
    setTxt('m-gdn', `${Math.round(r.adn1)} / ${Math.round(r.dng11)} Hz`);
    setTxt('m-legs', `${r.t1_leg.toFixed(0)} / ${r.t2_leg.toFixed(0)} / ${r.t3_leg.toFixed(0)}`);
    setTxt('rt-badge', `${m.rt.toFixed(2)}× RT`);
    setTxt('sim-clock', `t = ${(m.simMs / 1000).toFixed(2)} s`);

    setTxt('cx-pfl3', `${(r.pfl3_r - r.pfl3_l >= 0 ? '+' : '')}${(r.pfl3_r - r.pfl3_l).toFixed(1)} Hz`);
    setTxt('cx-dna02', `${(r.dna02_r - r.dna02_l >= 0 ? '+' : '')}${(r.dna02_r - r.dna02_l).toFixed(1)} Hz`);

    const mxLeg = Math.max(25, r.t1_leg, r.t2_leg, r.t3_leg);
    document.getElementById('bar-t1').style.width = `${Math.min(100, (r.t1_leg / mxLeg) * 100)}%`;
    document.getElementById('bar-t2').style.width = `${Math.min(100, (r.t2_leg / mxLeg) * 100)}%`;
    document.getElementById('bar-t3').style.width = `${Math.min(100, (r.t3_leg / mxLeg) * 100)}%`;
    setTxt('val-t1', r.t1_leg.toFixed(1));
    setTxt('val-t2', r.t2_leg.toFixed(1));
    setTxt('val-t3', r.t3_leg.toFixed(1));
    const avg23 = 0.5 * (r.t2_leg + r.t3_leg);
    setTxt('t1-ratio', r.t1_leg > 0.5 && avg23 > 0.1 ? `${(r.t1_leg / avg23).toFixed(2)}× T1` : '—');

    pushH('gf', r.dnp01_gf); pushH('ttmn', r.ttmn);
    pushH('pip10', r.pip10); pushH('dpr1', r.dpr1);
    pushH('vms', r.vms11_16); pushH('wing', r.wing_steer);
    pushH('gdn', r.adn1); pushH('legs', r.t1_leg);
    drawSpark('sp-gf', hist.gf, '#fb7185', 420);
    drawSpark('sp-ttmn', hist.ttmn, '#f43f5e', 160);
    drawSpark('sp-pip10', hist.pip10, '#f59e0b', 100);
    drawSpark('sp-dpr1', hist.dpr1, '#fbbf24', 180);
    drawSpark('sp-vms', hist.vms, '#fcd34d', 80);
    drawSpark('sp-wing', hist.wing, '#fde68a', 60);
    drawSpark('sp-gdn', hist.gdn, '#34d399', 300);
    drawSpark('sp-legs', hist.legs, '#10b981', 30);

    const toggleCls = (id, on) => document.getElementById(id)?.classList.toggle('active', !!on);
    toggleCls('btn-court', a.court);
    toggleCls('btn-lc10', a.lc10);
    toggleCls('btn-loom', a.loom);
    toggleCls('btn-ant', a.ant);
    toggleCls('btn-eye', a.eye);
    toggleCls('btn-sugar', a.sugar);
    const activeNames = [];
    if (a.court) activeNames.push('P1 100Hz');
    if (a.lc10) activeNames.push('LC10a 120Hz');
    if (a.loom) activeNames.push('Loom 150Hz');
    if (a.ant) activeNames.push('JO 120Hz');
    if (a.eye) activeNames.push('BM_InOm 120Hz');
    if (a.sugar) activeNames.push('LB3bc 150Hz');
    if (a.cxGoal !== null) activeNames.push(`CX Goal ${a.cxGoal}°`);
    setTxt('active-stim', activeNames.length ? activeNames.join(' + ') : 'No stimulus active');

    const bb = document.getElementById('beh-badge');
    if (bb) {
      if (r.dnp01_gf > 50) { bb.textContent = 'ESCAPE (GF → TTMn)'; bb.className = 'beh-badge beh-loom'; }
      else if (r.pip10 > 5 || r.dpr1 > 5) { bb.textContent = 'COURTSHIP SONG (P1→Wing)'; bb.className = 'beh-badge beh-song'; }
      else if (r.t1_leg > 3) { bb.textContent = 'T1 FRONT-LEG GROOM'; bb.className = 'beh-badge beh-groom'; }
      else { bb.textContent = 'IDLE • WAITING'; bb.className = 'beh-badge'; }
    }
  } else if (m.type === 'error') {
    setStatus('MaleCNS worker error: ' + m.message);
  }
};

const wireToggle = (id, key, msg) => {
  document.getElementById(id)?.addEventListener('click', () => {
    worker.postMessage({ cmd: 'toggle', key });
    setStatus(msg);
  });
};
wireToggle('btn-court', 'court', 'Toggled P1_strict (47n @ 100 Hz) → pIP10 / dPR1 / vMS / wing steering MNs.');
wireToggle('btn-lc10', 'lc10', 'Toggled LC10a (100n @ 120 Hz) visual courtship target.');
wireToggle('btn-loom', 'loom', 'Toggled LPLC2+LC4 (150 Hz) → GF/TTMn (chemical-only; ShakB omitted) + courtship interrupt.');
wireToggle('btn-ant', 'ant', 'Toggled JO antennal mechanosensors (120 Hz) → aDN1/DNg11 → T1 > T2/T3 leg MNs.');
wireToggle('btn-eye', 'eye', 'Toggled BM_InOm eye bristles (120 Hz) → aDN1 → T1 > T2/T3 leg MNs.');
wireToggle('btn-sugar', 'sugar', 'Toggled MaleCNS LB3bc (34n @ 150 Hz) Sugar GRNs.');

document.getElementById('btn-court-loom')?.addEventListener('click', () => {
  worker.postMessage({ cmd: 'preset', state: { court: true, loom: true } });
  setStatus('P1 + Predator Loom! Watch GF/TTMn fire while ALL 3 courtship hubs (pIP10/dPR1/vMS) drop to 0 Hz.');
});
document.getElementById('btn-clear')?.addEventListener('click', () => {
  worker.postMessage({ cmd: 'clear' });
  document.querySelectorAll('#cx-goal-row .seg').forEach((b) => b.classList.toggle('active', b.dataset.goal === 'off'));
  setStatus('All drives cleared — network reset to silent resting state.');
});
document.querySelectorAll('#cx-goal-row .seg').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#cx-goal-row .seg').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const g = btn.dataset.goal === 'off' ? null : Number(btn.dataset.goal);
    worker.postMessage({ cmd: 'set_cx_goal', goal: g });
    setStatus(g === null ? 'CX open-loop goal probe OFF.' : `CX goal probe ${g}° (fixed heading=90°) — raw EPG+FC2 → PFL3 → DNa02 (zero DC subtraction).`);
  });
});

worker.postMessage({ cmd: 'init', url: new URL('./assets/malecns_subconnectome_v6.bin', window.location.href).href });
