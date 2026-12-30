// maleCnsWorker.js — Dedicated Web Worker for MaleCNS v1.0 Brain+VNC (MCSUB01, v6.0)
import { MaleCNSSubConnectome, EventDrivenMaleCNSBrain } from './maleCnsEngine.js';

let conn = null;
let brain = null;
let timer = null;
let simMs = 0;
let lastWall = performance.now();

const active = {
  court: false,
  lc10: false,
  loom: false,
  ant: false,
  eye: false,
  sugar: false,
  cxGoal: null, // null | 0 | 90 | 180 | 270
};

const ema = {};
const poiIdx = new Int32Array(2048);
const poiRate = new Float32Array(2048);
let poiLen = 0;

function pushArr(arr, hz) {
  if (!arr || hz <= 0.1) return;
  for (let i = 0; i < arr.length && poiLen < poiIdx.length; i++) {
    poiIdx[poiLen] = arr[i];
    poiRate[poiLen] = hz;
    poiLen++;
  }
}

function vonMises(thetaDeg, centerDeg, peakHz, kappa = 3.0) {
  const d = ((thetaDeg - centerDeg) * Math.PI) / 180.0;
  return peakHz * Math.exp(kappa * (Math.cos(d) - 1.0));
}

function stepLoop() {
  if (!brain || !conn) return;
  const G = conn.groups;
  poiLen = 0;
  if (active.court) pushArr(G.p1_strict, 100);
  if (active.lc10) pushArr(G.lc10a, 120);
  if (active.loom) { pushArr(G.lplc2, 150); pushArr(G.lc4, 150); }
  if (active.ant) pushArr(G.jo_groom, 120);
  if (active.eye) pushArr(G.bm_inom, 120);
  if (active.sugar) pushArr(G.sugar_lb3bc, 150);
  if (active.cxGoal !== null) {
    // Open-loop probe: fixed heading=90 deg vs chosen goal (0/90/180/270 deg)
    const epgH = 90.0;
    for (let i = 0; i < G.epg.length && poiLen < poiIdx.length; i++) {
      poiIdx[poiLen] = G.epg[i];
      poiRate[poiLen] = vonMises(conn.epgThetaDeg[i], epgH, 80.0, 3.0);
      poiLen++;
    }
    for (let i = 0; i < G.fc2.length && poiLen < poiIdx.length; i++) {
      poiIdx[poiLen] = G.fc2[i];
      poiRate[poiLen] = vonMises(conn.fc2ThetaDeg[i], active.cxGoal, 220.0, 3.0);
      poiLen++;
    }
  }

  brain.resetWindow();
  const winSteps = 250; // 25 ms sim
  for (let s = 0; s < winSteps; s++) {
    brain.step(poiIdx, poiRate, poiLen, (s % 5) === 0);
  }
  const winS = (winSteps * brain.dt) * 1e-3;
  const raw = brain.getRatesHz(winS);
  const alpha = 0.28;
  for (const [k, v] of Object.entries(raw)) {
    const prev = ema[k] || 0;
    const nxt = prev * (1 - alpha) + v * alpha;
    ema[k] = nxt < 0.08 ? 0 : nxt;
  }

  const now = performance.now();
  const dtWall = Math.max(1e-4, (now - lastWall) * 1e-3);
  lastWall = now;
  simMs += winSteps * brain.dt;

  self.postMessage({
    type: 'tick',
    rates: { ...ema },
    spikes: brain.spikeAccum.slice(0, 1200),
    simMs,
    rt: winS / dtWall,
    active: { ...active },
  });
  timer = setTimeout(stepLoop, 0);
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.cmd === 'init') {
    try {
      const resp = await fetch(m.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${m.url}`);
      const buf = await resp.arrayBuffer();
      conn = MaleCNSSubConnectome.fromArrayBuffer(buf);
      brain = new EventDrivenMaleCNSBrain(conn, 42);
      lastWall = performance.now();
      self.postMessage({
        type: 'ready',
        nNeurons: conn.nNeurons,
        nEdges: conn.nEdges,
        pos3d: conn.pos3d,
        roleTag: conn.roleTag,
      });
      if (timer) clearTimeout(timer);
      stepLoop();
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err) });
    }
    return;
  }
  if (!brain) return;
  if (m.cmd === 'toggle' && m.key in active) {
    active[m.key] = !active[m.key];
  } else if (m.cmd === 'preset') {
    Object.assign(active, { court: false, lc10: false, loom: false, ant: false, eye: false, sugar: false }, m.state || {});
  } else if (m.cmd === 'set_cx_goal') {
    active.cxGoal = m.goal === null ? null : Number(m.goal);
  } else if (m.cmd === 'clear') {
    Object.assign(active, { court: false, lc10: false, loom: false, ant: false, eye: false, sugar: false, cxGoal: null });
    brain.reset();
    for (const k of Object.keys(ema)) ema[k] = 0;
  }
};
