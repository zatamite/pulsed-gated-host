// cobaMain.js — Window Into the Mind v7.0 (COBASUB1 3D Hologram & Real Telemetry)
import * as THREE from 'three';

const wrap = document.getElementById('coba-3d-wrap');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 40);
camera.position.set(0, 0.1, 6.2);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
wrap.appendChild(renderer.domElement);

const group = new THREE.Group();
scene.add(group);

let colorAttr = null;
let baseColors = null;
let glowArr = null;
let nPts = 0;

const ROLE_COLORS = [
  [0.18, 0.83, 0.75], // 0: Brain teal
  [0.22, 0.74, 0.97], // 1: Optic cyan
  [0.98, 0.44, 0.52], // 2: AN/SA/DN coral
  [0.65, 0.55, 0.98], // 3: VNC sensory violet
];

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
  nPts = roleTag.length;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(pos3d, 3));
  const cols = new Float32Array(nPts * 3);
  baseColors = new Float32Array(nPts * 3);
  glowArr = new Float32Array(nPts);
  for (let i = 0; i < nPts; i++) {
    const rc = ROLE_COLORS[roleTag[i]] || ROLE_COLORS[0];
    baseColors[i * 3] = rc[0] * 0.42;
    baseColors[i * 3 + 1] = rc[1] * 0.42;
    baseColors[i * 3 + 2] = rc[2] * 0.42;
    cols[i * 3] = baseColors[i * 3];
    cols[i * 3 + 1] = baseColors[i * 3 + 1];
    cols[i * 3 + 2] = baseColors[i * 3 + 2];
  }
  colorAttr = new THREE.BufferAttribute(cols, 3);
  geom.setAttribute('color', colorAttr);
  group.add(new THREE.Points(geom, new THREE.PointsMaterial({
    size: 0.068, vertexColors: true, transparent: true, opacity: 0.92,
    blending: THREE.AdditiveBlending, depthWrite: false,
  })));
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.75, 0.008, 8, 48),
    new THREE.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.28 })
  );
  ring.rotation.x = Math.PI / 2;
  ring.position.y = -0.10;
  group.add(ring);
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

function animate() {
  requestAnimationFrame(animate);
  group.rotation.y += 0.0032;
  if (colorAttr && glowArr) {
    const cols = colorAttr.array;
    let dirty = false;
    for (let i = 0; i < nPts; i++) {
      if (glowArr[i] > 0.01) {
        const g = glowArr[i];
        cols[i * 3] = Math.min(1, baseColors[i * 3] + g * 0.92);
        cols[i * 3 + 1] = Math.min(1, baseColors[i * 3 + 1] + g * 0.95);
        cols[i * 3 + 2] = Math.min(1, baseColors[i * 3 + 2] + g * 0.95);
        glowArr[i] *= 0.82;
        dirty = true;
      }
    }
    if (dirty) colorAttr.needsUpdate = true;
  }
  drawRetina();
  renderer.render(scene, camera);
}
animate();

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
      for (let i = 0; i < m.spikes.length; i++) glowArr[m.spikes[i]] = 1.0;
    }
  }
};
