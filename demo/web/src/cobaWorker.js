// cobaWorker.js — Dedicated Web Worker for Window Into the Mind v7.0 (COBASUB1)
import { COBASubConnectome, COBABrowserBrain, LaminaOFFFast, LaminaOFFSlow } from './cobaEngine.js';

let conn = null;
let brain = null;
let timer = null;
let simMs = 0;
let lastWall = performance.now();

const state = {
  mode: 'coba',           // 'coba' | 'cuba_exact'
  opto: 'off',            // 'off' | 'cw' | 'ccw' | 'flicker' | 'static'
  proprio: false,
  shamShuf: false,
  silenceAN: false,
  silenceSA: false,
  loom: 'off',            // 'off' | 'expand' | 'cloud'
  sugar: false,
  cxGoal: null,           // null | 0 | 90 | 180 | 270
};

let loomPhase = 0;
const ema = {};
const poiIdx = new Int32Array(2048);
const poiRate = new Float32Array(2048);
let poiLen = 0;

let f2L = null, f2R = null, f3L = null, f3R = null;
let d2L = null, d2R = null, d3L = null, d3R = null;
let r2L = null, r2R = null, r3L = null, r3R = null;

const K_U = 1.5;
const SPEED_U = 2.0;
const L2_MV = 7.0;
const L3_MV = 10.5;
const FRAME_STEPS = 20;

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

function initFilters() {
  const e = conn.eye;
  const fms = FRAME_STEPS * 0.1;
  f2L = new LaminaOFFFast(e.l2_l.idx.length, fms);
  f2R = new LaminaOFFFast(e.l2_r.idx.length, fms);
  f3L = new LaminaOFFSlow(e.l3_l.idx.length, fms);
  f3R = new LaminaOFFSlow(e.l3_r.idx.length, fms);
  d2L = new Float32Array(e.l2_l.idx.length);
  d2R = new Float32Array(e.l2_r.idx.length);
  d3L = new Float32Array(e.l3_l.idx.length);
  d3R = new Float32Array(e.l3_r.idx.length);
  r2L = new Float32Array(e.l2_l.idx.length);
  r2R = new Float32Array(e.l2_r.idx.length);
  r3L = new Float32Array(e.l3_l.idx.length);
  r3R = new Float32Array(e.l3_r.idx.length);
}

function updateGradedStimulus() {
  brain.clearGradedDrive();
  const e = conn.eye;
  const tS = simMs * 1e-3;
  let activeVisual = false;

  if (state.opto !== 'off') {
    activeVisual = true;
    const fillBar = (uArr, outD, dir) => {
      for (let i = 0; i < uArr.length; i++) {
        outD[i] = Math.sin(2.0 * Math.PI * (K_U * uArr[i] + dir * SPEED_U * tS)) < -0.5 ? 1.0 : 0.0;
      }
    };
    if (state.opto === 'cw') {
      fillBar(e.l2_l.u, d2L, +1); fillBar(e.l3_l.u, d3L, +1);
      fillBar(e.l2_r.u, d2R, -1); fillBar(e.l3_r.u, d3R, -1);
    } else if (state.opto === 'ccw') {
      fillBar(e.l2_l.u, d2L, -1); fillBar(e.l3_l.u, d3L, -1);
      fillBar(e.l2_r.u, d2R, +1); fillBar(e.l3_r.u, d3R, +1);
    } else if (state.opto === 'flicker') {
      const fv = Math.sin(2.0 * Math.PI * SPEED_U * tS) < -0.5 ? 1.0 : 0.0;
      d2L.fill(fv); d2R.fill(fv); d3L.fill(fv); d3R.fill(fv);
    } else {
      d2L.fill(0); d2R.fill(0); d3L.fill(0); d3R.fill(0);
    }
  } else if (state.loom !== 'off') {
    activeVisual = true;
    loomPhase = (loomPhase + 0.004) % 1.0;
    const r = 0.05 + 0.90 * Math.pow(loomPhase, 2.2);
    const areaDim = Math.min(1.0, (Math.PI * r * r) / 4.0);
    const fillDisc = (uA, vA, outD) => {
      for (let i = 0; i < uA.length; i++) {
        const rad = Math.hypot(uA[i], vA[i]);
        outD[i] = Math.max(0.0, Math.min(1.0, (r - rad) / 0.08 + 0.5));
      }
    };
    if (state.loom === 'expand') {
      fillDisc(e.l2_l.u, e.l2_l.v, d2L); fillDisc(e.l2_r.u, e.l2_r.v, d2R);
      fillDisc(e.l3_l.u, e.l3_l.v, d3L); fillDisc(e.l3_r.u, e.l3_r.v, d3R);
    } else {
      d2L.fill(areaDim); d2R.fill(areaDim); d3L.fill(areaDim); d3R.fill(areaDim);
    }
  }

  if (activeVisual) {
    f2L.step(d2L, r2L); f2R.step(d2R, r2R);
    f3L.step(d3L, r3L); f3R.step(d3R, r3R);
    brain.setGradedDrive(e.l2_l.idx, r2L, L2_MV);
    brain.setGradedDrive(e.l2_r.idx, r2R, L2_MV);
    brain.setGradedDrive(e.l3_l.idx, r3L, L3_MV);
    brain.setGradedDrive(e.l3_r.idx, r3R, L3_MV);
  }
}

let shamTick = 0;
function stepLoop() {
  if (!brain || !conn) return;
  const G = conn.groups;
  brain.setMode(state.mode);
  brain.setSilencing(state.silenceAN, state.silenceSA);

  poiLen = 0;
  if (state.proprio) {
    const sens = G.vnc_sens || [];
    if (state.shamShuf) {
      shamTick++;
      for (let i = 0; i < sens.length && poiLen < poiIdx.length; i++) {
        const hz = ((i * 37 + shamTick * 13) % 11 === 0) ? 160 : 35;
        poiIdx[poiLen] = sens[i];
        poiRate[poiLen] = hz;
        poiLen++;
      }
    } else {
      pushArr(sens, 75);
    }
    pushArr(G.odn1, 100);
  }
  if (state.loom === 'expand') {
    // Low physiological supplement only if graded visual loom is active (zero direct GF drive!)
    pushArr(G.lplc2, 30); pushArr(G.lc4, 30);
  } else if (state.sugar) {
    pushArr(G.sugar_lb3bc, 150);
  }
  if (state.cxGoal !== null) {
    for (let i = 0; i < G.epg.length && poiLen < poiIdx.length; i++) {
      poiIdx[poiLen] = G.epg[i];
      poiRate[poiLen] = vonMises(conn.epgThetaDeg[i] || 0, 90.0, 80.0);
      poiLen++;
    }
    for (let i = 0; i < G.fc2.length && poiLen < poiIdx.length; i++) {
      poiIdx[poiLen] = G.fc2[i];
      poiRate[poiLen] = vonMises(conn.fc2ThetaDeg[i] || 0, state.cxGoal, 220.0);
      poiLen++;
    }
  }

  brain.resetCounts();
  const winFrames = 4; // 8 ms per UI packet
  const activeSpk = [];
  for (let fr = 0; fr < winFrames; fr++) {
    updateGradedStimulus();
    for (let s = 0; s < FRAME_STEPS; s++) {
      const sp = brain.step(poiIdx, poiRate, poiLen);
      for (let j = 0; j < sp.length; j++) activeSpk.push(sp[j]);
    }
    simMs += FRAME_STEPS * 0.1;
  }

  const winSec = (winFrames * FRAME_STEPS * 0.1) * 1e-3;
  const rates = {};
  for (const k of brain.tracked) {
    const nGrp = (G[k] && G[k].length) ? G[k].length : 1;
    const hz = brain.counts[k] / (winSec * nGrp);
    ema[k] = ema[k] === undefined ? hz : (ema[k] * 0.72 + hz * 0.28);
    rates[k] = ema[k];
  }
  const popHz = brain.totalSpikes / (winSec * conn.nNeurons);
  ema.pop = ema.pop === undefined ? popHz : (ema.pop * 0.72 + popHz * 0.28);

  const now = performance.now();
  const wallSec = Math.max(1e-4, (now - lastWall) * 1e-3);
  lastWall = now;
  const rt = winSec / wallSec;

  self.postMessage({
    type: 'telemetry',
    simMs,
    rt,
    mode: state.mode,
    popHz: ema.pop,
    rates,
    spikes: activeSpk.length > 260 ? activeSpk.slice(activeSpk.length - 260) : activeSpk,
    loomPhase,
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
      conn = COBASubConnectome.fromArrayBuffer(buf);
      brain = new COBABrowserBrain(conn, 70);
      initFilters();
      lastWall = performance.now();
      self.postMessage({
        type: 'ready',
        nNeurons: conn.nNeurons,
        nEdges: conn.nEdges,
        nGraded: conn.meta.n_graded,
        pos3d: conn.pos3d,
        roleTag: conn.roleTag,
        groupCounts: Object.fromEntries(Object.entries(conn.groups).map(([k, a]) => [k, a.length])),
      });
      if (timer) clearTimeout(timer);
      stepLoop();
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err) });
    }
    return;
  }
  if (!brain) return;
  if (m.cmd === 'set_state') {
    Object.assign(state, m.patch || {});
    if (m.patch && m.patch.opto && m.patch.opto !== 'off') state.loom = 'off';
    if (m.patch && m.patch.loom && m.patch.loom !== 'off') { state.opto = 'off'; loomPhase = 0; }
  } else if (m.cmd === 'clear') {
    Object.assign(state, { opto: 'off', proprio: false, shamShuf: false, silenceAN: false, silenceSA: false, loom: 'off', sugar: false, cxGoal: null });
    brain.reset();
    f2L.reset(); f2R.reset(); f3L.reset(); f3R.reset();
    for (const k of Object.keys(ema)) ema[k] = 0;
  }
};
