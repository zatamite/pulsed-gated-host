// cobaMain.js — Window Into the Mind v7.0 (COBASUB1 3D Hologram & Live Signal-Flow)
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const wrap = document.getElementById('coba-3d-wrap');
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
controls.autoRotateSpeed = 0.5;
controls.minDistance = 2.0;
controls.maxDistance = 12.0;

const group = new THREE.Group();
scene.add(group);

const ROLE_COLORS = [
  [0.18, 0.83, 0.75], // 0: Brain teal
  [0.22, 0.74, 0.97], // 1: Optic cyan
  [0.98, 0.44, 0.52], // 2: AN/SA/DN coral
  [0.65, 0.55, 0.98], // 3: VNC sensory violet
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

const overlay = document.createElement('div');
overlay.style.cssText = 'position:absolute;inset:0;pointer-events:none;font:600 9.5px/1.2 Consolas,monospace;letter-spacing:.06em;color:rgba(226,232,240,.65);padding:10px 12px;';
overlay.innerHTML = `
  <div style="position:absolute;top:10px;left:12px;color:#38bdf8">OPTIC LOBES (L2/L3→T5)</div>
  <div style="position:absolute;top:10px;right:12px;color:#2dd4bf">CENTRAL BRAIN</div>
  <div style="position:absolute;bottom:28px;left:12px;color:#fb7185">ASCENDING AN/SA</div>
  <div style="position:absolute;bottom:28px;right:12px;color:#a78bfa">VNC SENSORY</div>
  <div id="coba-spike-hud" style="position:absolute;bottom:8px;left:50%;transform:translateX(-50%);background:rgba(15,23,42,.72);border:1px solid rgba(45,212,191,.28);border-radius:999px;padding:2px 10px;color:#e2e8f0;white-space:nowrap;">0 spikes/tick</div>
  <div id="coba-idle-hint" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:rgba(15,23,42,.78);border:1px dashed rgba(45,212,191,.45);border-radius:8px;padding:6px 12px;color:#99f6e4;font-size:10.5px;text-align:center;">Click a stimulus on the left to fire live spikes</div>
`;
wrap.appendChild(overlay);
const spikeHud = document.getElementById('coba-spike-hud');
const idleHint = document.getElementById('coba-idle-hint');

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
  t5a_l: 0, t5a_r: 0, t5b_l: 0, t5b_r: 0, hs_l: 0, hs_r: 0, dnp15_l: 0, dnp15_r: 0,
  mdn: 0, dna02_l: 0, dna02_r: 0, lplc2: 0, lc4: 0, gf: 0, mn9: 0,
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

function buildCloud(pos3d, roleTag) {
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
    baseColors[i * 3] = rc[0] * 0.22;
    baseColors[i * 3 + 1] = rc[1] * 0.22;
    baseColors[i * 3 + 2] = rc[2] * 0.22;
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
    size: 0.052,
    map: GLOW_TEX,
    vertexColors: true,
    transparent: true,
    opacity: 0.68,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  })));

  // Dedicated bright spike-flare pool (real m.spikes)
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

  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.75, 0.008, 8, 48),
    new THREE.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.22 })
  );
  ring.rotation.x = Math.PI / 2;
  ring.position.y = centroids[2].y;
  group.add(ring);

  // 4 real-rate-driven 3D Signal-Flow pathways (0 Hz = completely hidden)
  const cBrain = centroids[0], cOptic = centroids[1], cAsc = centroids[2], cVnc = centroids[3];
  makeArcPathway(cOptic, cBrain, new THREE.Vector3(-0.35, 0.45, 0.5), 0x38bdf8, () => Math.max(Math.abs((liveRates.hs_r || 0) - (liveRates.hs_l || 0)) / 30, Math.abs((liveRates.dnp15_r || 0) - (liveRates.dnp15_l || 0)) / 18));
  makeArcPathway(cVnc, cBrain, new THREE.Vector3(0.65, -0.05, 0.5), 0xa78bfa, () => Math.max((liveRates.mdn || 0) / 80, 0.5 * ((liveRates.dna02_l || 0) + (liveRates.dna02_r || 0)) / 35));
  makeArcPathway(cOptic, cAsc, new THREE.Vector3(-0.75, 0.05, -0.5), 0xfb7185, () => Math.max((liveRates.lplc2 || 0) / 25, (liveRates.lc4 || 0) / 25, (liveRates.gf || 0) / 20));
  makeArcPathway(cBrain, cAsc, new THREE.Vector3(0.55, 0.2, -0.5), 0xf59e0b, () => Math.max((liveRates.mn9 || 0) / 40, Math.abs((liveRates.dna02_r || 0) - (liveRates.dna02_l || 0)) / 25));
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

// 2D retina grating preview canvas
const retC = document.getElementById('retina-canvas');
const retCtx = retC.getContext('2d');
let curState = {
  mode: 'coba', opto: 'off', proprio: false, shamShuf: false,
  silenceAN: false, silenceSA: false, loom: 'off', sugar: false, cxGoal: null,
};
let curSimMs = 0;
let curLoomPhase = 0;

function drawRetina() {
  const W = retC.width, H = retC.height;
  retCtx.fillStyle = '#041013';
  retCtx.fillRect(0, 0, W, H);
  const tS = curSimMs * 1e-3;
  if (curState.opto === 'cw' || curState.opto === 'ccw') {
    const sgn = curState.opto === 'cw' ? 1 : -1;
    for (let x = 0; x < W; x += 2) {
      const u = (x / W) * 2 - 1;
      const darkL = Math.sin(2 * Math.PI * (1.5 * u + sgn * 2.0 * tS)) < -0.5;
      retCtx.fillStyle = darkL ? '#0f172a' : '#38bdf8';
      retCtx.fillRect(x, 0, 2, H);
    }
  } else if (curState.opto === 'flicker') {
    const dark = Math.sin(2 * Math.PI * 2.0 * tS) < -0.5;
    retCtx.fillStyle = dark ? '#0f172a' : '#38bdf8';
    retCtx.fillRect(0, 0, W, H);
  } else if (curState.opto === 'static') {
    retCtx.fillStyle = '#38bdf8';
    retCtx.fillRect(0, 0, W, H);
  } else if (curState.loom === 'expand' || curState.loom === 'cloud') {
    const r = 0.05 + 0.90 * Math.pow(curLoomPhase, 2.2);
    retCtx.fillStyle = '#38bdf8';
    retCtx.fillRect(0, 0, W, H);
    if (curState.loom === 'expand') {
      retCtx.fillStyle = '#090f1a';
      retCtx.beginPath();
      retCtx.arc(W / 2, H / 2, r * H * 0.55, 0, Math.PI * 2);
      retCtx.fill();
    } else {
      const a = Math.min(1, (Math.PI * r * r) / 4);
      retCtx.fillStyle = `rgba(9,15,26,${a.toFixed(2)})`;
      retCtx.fillRect(0, 0, W, H);
    }
  }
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
        cols[i * 3] = Math.min(1, baseColors[i * 3] + g * 0.92);
        cols[i * 3 + 1] = Math.min(1, baseColors[i * 3 + 1] + g * 0.95);
        cols[i * 3 + 2] = Math.min(1, baseColors[i * 3 + 2] + g * 0.95);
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

  drawRetina();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

const $ = (id) => document.getElementById(id);
function setMeter(barId, valId, hz, maxHz, signed = false) {
  const b = $(barId), v = $(valId);
  if (!b || !v) return;
  const pct = Math.max(0, Math.min(100, (Math.abs(hz) / maxHz) * 100));
  b.style.width = `${pct.toFixed(1)}%`;
  v.textContent = `${signed && hz >= 0 ? '+' : ''}${hz.toFixed(1)} Hz`;
}

const worker = new Worker(new URL('./cobaWorker.js', import.meta.url), { type: 'module' });
worker.postMessage({ cmd: 'init', url: new URL('./assets/coba_subconnectome_v7.bin', window.location.href).href });

function syncUI() {
  document.querySelectorAll('[data-mode]').forEach((b) => b.classList.toggle('active', b.dataset.mode === curState.mode));
  document.querySelectorAll('[data-opto]').forEach((b) => b.classList.toggle('active', b.dataset.opto === curState.opto));
  document.querySelectorAll('[data-goal]').forEach((b) => {
    const g = curState.cxGoal === null ? 'off' : String(curState.cxGoal);
    b.classList.toggle('active', b.dataset.goal === g);
  });
  $('btn-proprio').classList.toggle('active', curState.proprio && !curState.shamShuf);
  $('btn-sham').classList.toggle('active', curState.proprio && curState.shamShuf);
  $('btn-sil-an').classList.toggle('active', curState.silenceAN && !curState.silenceSA);
  $('btn-sil-ansa').classList.toggle('active', curState.silenceAN && curState.silenceSA);
  $('btn-loom-exp').classList.toggle('active', curState.loom === 'expand');
  $('btn-loom-cld').classList.toggle('active', curState.loom === 'cloud');
  $('btn-sugar').classList.toggle('active', curState.sugar);

  const tags = [];
  if (curState.opto !== 'off') tags.push(`OPTOMOTOR ${curState.opto.toUpperCase()}`);
  if (curState.proprio) tags.push(curState.shamShuf ? 'SHAM SHUFFLED' : 'PROPRIO DRIVE');
  if (curState.silenceAN) tags.push(curState.silenceSA ? 'AN+SA SILENCED' : 'AN SILENCED');
  if (curState.loom !== 'off') tags.push(`LOOM ${curState.loom.toUpperCase()}`);
  if (curState.sugar) tags.push('SUGAR LB3bc');
  if (curState.cxGoal !== null) tags.push(`CX ${curState.cxGoal}°`);
  $('active-stim').textContent = tags.length ? tags.join(' + ') : 'No stimulus active';
}

function sendPatch(patch) {
  Object.assign(curState, patch);
  if (patch.opto && patch.opto !== 'off') curState.loom = 'off';
  if (patch.loom && patch.loom !== 'off') curState.opto = 'off';
  worker.postMessage({ cmd: 'set_state', patch });
  syncUI();
}

document.querySelectorAll('[data-mode]').forEach((b) => b.onclick = () => sendPatch({ mode: b.dataset.mode }));
document.querySelectorAll('[data-opto]').forEach((b) => b.onclick = () => sendPatch({ opto: curState.opto === b.dataset.opto ? 'off' : b.dataset.opto }));
document.querySelectorAll('[data-goal]').forEach((b) => b.onclick = () => sendPatch({ cxGoal: b.dataset.goal === 'off' ? null : Number(b.dataset.goal) }));
$('btn-proprio').onclick = () => sendPatch(curState.proprio && !curState.shamShuf ? { proprio: false, shamShuf: false } : { proprio: true, shamShuf: false });
$('btn-sham').onclick = () => sendPatch(curState.proprio && curState.shamShuf ? { proprio: false, shamShuf: false } : { proprio: true, shamShuf: true });
$('btn-sil-an').onclick = () => sendPatch(curState.silenceAN && !curState.silenceSA ? { silenceAN: false, silenceSA: false } : { silenceAN: true, silenceSA: false });
$('btn-sil-ansa').onclick = () => sendPatch(curState.silenceAN && curState.silenceSA ? { silenceAN: false, silenceSA: false } : { silenceAN: true, silenceSA: true });
$('btn-loom-exp').onclick = () => sendPatch({ loom: curState.loom === 'expand' ? 'off' : 'expand' });
$('btn-loom-cld').onclick = () => sendPatch({ loom: curState.loom === 'cloud' ? 'off' : 'cloud' });
$('btn-sugar').onclick = () => sendPatch({ sugar: !curState.sugar });
$('btn-clear').onclick = () => {
  curState = { mode: curState.mode, opto: 'off', proprio: false, shamShuf: false, silenceAN: false, silenceSA: false, loom: 'off', sugar: false, cxGoal: null };
  worker.postMessage({ cmd: 'clear' });
  syncUI();
};

worker.onmessage = (ev) => {
  const m = ev.data || {};
  if (m.type === 'ready') {
    buildCloud(m.pos3d, m.roleTag);
    $('sub-meta').textContent = `MaleCNS v1.0 • ${m.nNeurons.toLocaleString()} N / ${m.nEdges.toLocaleString()} E • ${m.nGraded} Graded L2/L3 (Job 53 GO Gates)`;
    $('mode-badge').textContent = 'LIVE COBA';
    $('mode-badge').className = 'badge badge-live';
    syncUI();
  } else if (m.type === 'error') {
    $('mode-badge').textContent = 'ERROR';
    $('active-stim').textContent = m.message;
  } else if (m.type === 'telemetry') {
    curSimMs = m.simMs;
    curLoomPhase = m.loomPhase || 0;
    $('rt-badge').textContent = `${m.rt.toFixed(2)}× RT`;
    $('mode-badge').textContent = m.mode === 'coba' ? 'LIVE COBA' : 'CUBA-EXACT';
    const r = m.rates || {};
    Object.assign(liveRates, r);
    const spLen = m.spikes ? m.spikes.length : 0;
    const anyStim = !!(curState.opto !== 'off' || curState.proprio || curState.silenceAN || curState.loom !== 'off' || curState.sugar || curState.cxGoal !== null);
    if (spikeHud) spikeHud.textContent = `${spLen.toLocaleString()} spikes/tick`;
    if (idleHint) idleHint.style.display = (anyStim || spLen > 2) ? 'none' : 'block';

    setMeter('m-t5a', 'v-t5a', (r.t5a_r || 0) - (r.t5a_l || 0), 25, true);
    setMeter('m-t5b', 'v-t5b', (r.t5b_r || 0) - (r.t5b_l || 0), 25, true);
    setMeter('m-hs', 'v-hs', (r.hs_r || 0) - (r.hs_l || 0), 60, true);
    setMeter('m-dn15', 'v-dn15', (r.dnp15_r || 0) - (r.dnp15_l || 0), 30, true);
    setMeter('m-mdn', 'v-mdn', r.mdn || 0, 140);
    setMeter('m-dna02', 'v-dna02', 0.5 * ((r.dna02_l || 0) + (r.dna02_r || 0)), 60);
    setMeter('m-dna03', 'v-dna03', r.dna03 || 0, 60);
    setMeter('m-dnp09', 'v-dnp09', r.dnp09 || 0, 30);
    setMeter('m-adn', 'v-adn', r.adn || 0, 180);
    setMeter('m-t1', 'v-t1', r.t1_flex || 0, 60);
    setMeter('m-lplc2', 'v-lplc2', r.lplc2 || 0, 40);
    setMeter('m-lc4', 'v-lc4', r.lc4 || 0, 40);
    setMeter('m-gf', 'v-gf', r.gf || 0, 40);
    setMeter('m-mn9', 'v-mn9', r.mn9 || 0, 80);
    setMeter('m-d2rl', 'v-d2rl', (r.dna02_r || 0) - (r.dna02_l || 0), 40, true);

    const bb = $('beh-badge');
    if (curState.silenceAN && (r.mdn || 0) > 40) {
      bb.textContent = `MDN DISINHIBITED • ${m.popHz.toFixed(1)} Hz`;
      bb.className = 'beh-badge beh-warn';
    } else if (curState.opto !== 'off') {
      bb.textContent = `OFF-OPTOMOTOR ${curState.opto.toUpperCase()} • ${m.popHz.toFixed(1)} Hz`;
      bb.className = 'beh-badge beh-opto';
    } else {
      bb.textContent = `${m.mode.toUpperCase()} • ${m.popHz.toFixed(1)} Hz`;
      bb.className = 'beh-badge';
    }

    if (glowArr && m.spikes) {
      for (let i = 0; i < spLen; i++) {
        const id = m.spikes[i];
        if (id >= 0 && id < nPts) {
          glowArr[id] = 1.0;
          pushFlare(id);
        }
      }
    }
  }
};
