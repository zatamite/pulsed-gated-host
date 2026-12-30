// maleCnsMain.js — Window Into the Mind v6.0 MaleCNS Brain+VNC 3D Hologram & Telemetry
import * as THREE from 'three';

const wrap = document.getElementById('mcns-3d-wrap');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 40);
camera.position.set(0, 0.1, 6.2);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
wrap.appendChild(renderer.domElement);

const group = new THREE.Group();
scene.add(group);

let pointsMesh = null;
let colorAttr = null;
let baseColors = null;
let glowArr = null;
let nPts = 0;

const ROLE_COLORS = [
  [0.96, 0.62, 0.04], // 0: Brain amber
  [0.22, 0.74, 0.97], // 1: Optic cyan
  [0.98, 0.44, 0.52], // 2: Neck DN coral
  [0.75, 0.52, 0.99], // 3: VNC/Motor violet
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

function buildBrainCloud(pos3d, roleTag) {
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
  const mat = new THREE.PointsMaterial({
    size: 0.068,
    vertexColors: true,
    transparent: true,
    opacity: 0.92,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  pointsMesh = new THREE.Points(geom, mat);
  group.add(pointsMesh);

  // Subtle horizontal neck divider ring
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.75, 0.008, 8, 48),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.28 })
  );
  ring.rotation.x = Math.PI / 2;
  ring.position.y = -0.15;
  group.add(ring);
}

function animate() {
  requestAnimationFrame(animate);
  group.rotation.y += 0.0035;
  if (colorAttr && glowArr) {
    const cols = colorAttr.array;
    let dirty = false;
    for (let i = 0; i < nPts; i++) {
      if (glowArr[i] > 0.01) {
        const g = glowArr[i];
        cols[i * 3] = Math.min(1, baseColors[i * 3] + g * 0.95);
        cols[i * 3 + 1] = Math.min(1, baseColors[i * 3 + 1] + g * 0.95);
        cols[i * 3 + 2] = Math.min(1, baseColors[i * 3 + 2] + g * 0.85);
        glowArr[i] *= 0.82;
        dirty = true;
      }
    }
    if (dirty) colorAttr.needsUpdate = true;
  }
  renderer.render(scene, camera);
}
animate();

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
    if (glowArr && m.spikes) {
      for (let i = 0; i < m.spikes.length; i++) {
        const id = m.spikes[i];
        if (id >= 0 && id < nPts) glowArr[id] = 1.0;
      }
    }
    const r = m.rates;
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

    // CX goal probe readouts
    setTxt('cx-pfl3', `${(r.pfl3_r - r.pfl3_l >= 0 ? '+' : '')}${(r.pfl3_r - r.pfl3_l).toFixed(1)} Hz`);
    setTxt('cx-dna02', `${(r.dna02_r - r.dna02_l >= 0 ? '+' : '')}${(r.dna02_r - r.dna02_l).toFixed(1)} Hz`);

    // T1 selectivity bars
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

    // Sync active button highlights & behavior badge
    const a = m.active;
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
