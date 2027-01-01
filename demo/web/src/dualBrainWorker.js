// dualBrainWorker.js — Dedicated Web Worker running BOTH real connectomes simultaneously:
//   - Female: FlyWire v783 (DUALB01)
//   - Male:   MaleCNS v1.0 (DUALB01)
// Receives continuous physical sensory Hz from the 3D terrarium and returns real firing rates + spike clouds.

import { DualSubConnectome, DualBrainInstance } from './dualBrainEngine.js';

let fConn = null, fBrain = null;
let mConn = null, mBrain = null;
let timer = null;
let simMs = 0;
let lastWall = performance.now();
let running = true;

// Continuous sensory drive vectors (Hz) sent by gymMain.js world physics
const sensF = {
  sag: 120,
  pc1a: 45,
  pc1de: 0,
  job: 0,
  cva: 0,
  lc10a: 0,
  loom: 0,
  sugar: 0,
  bitter: 0,
  dustEye: 0,
};

const sensM = {
  lc10a: 0,
  vab3: 0,
  p1: 0,
  cva: 0,
  dnSong: 0,
  loom: 0,
  sugar: 0,
  bitter: 0,
  dustEye: 0,
  dustAnt: 0,
};

const fEma = {};
const mEma = {};
const fPoiIdx = new Int32Array(2048);
const fPoiRate = new Float32Array(2048);
const mPoiIdx = new Int32Array(2048);
const mPoiRate = new Float32Array(2048);

function pushArr(idxBuf, rateBuf, lenObj, arr, hz) {
  if (!arr || hz <= 0.5) return;
  for (let i = 0; i < arr.length && lenObj.n < idxBuf.length; i++) {
    idxBuf[lenObj.n] = arr[i];
    rateBuf[lenObj.n] = Math.min(350, hz);
    lenObj.n++;
  }
}

function stepLoop() {
  if (!running || !fBrain || !mBrain) return;

  // Pack Female v783 sensory inputs
  const FG = fConn.groups;
  const fL = { n: 0 };
  pushArr(fPoiIdx, fPoiRate, fL, FG.SAG, sensF.sag);
  pushArr(fPoiIdx, fPoiRate, fL, FG.pC1a, sensF.pc1a);
  pushArr(fPoiIdx, fPoiRate, fL, FG.pC1d_e, sensF.pc1de);
  pushArr(fPoiIdx, fPoiRate, fL, FG.JO_B, sensF.job);
  pushArr(fPoiIdx, fPoiRate, fL, FG.DA1_lPN, sensF.cva);
  pushArr(fPoiIdx, fPoiRate, fL, FG.LC10a, sensF.lc10a);
  pushArr(fPoiIdx, fPoiRate, fL, FG.LPLC2, sensF.loom);
  pushArr(fPoiIdx, fPoiRate, fL, FG.sugar_GRN, sensF.sugar);
  pushArr(fPoiIdx, fPoiRate, fL, FG.bitter_GRN, sensF.bitter);
  pushArr(fPoiIdx, fPoiRate, fL, FG.BM_InOm, sensF.dustEye);

  // Pack Male MaleCNS v1.0 sensory inputs
  const MG = mConn.groups;
  const mL = { n: 0 };
  pushArr(mPoiIdx, mPoiRate, mL, MG.LC10a, sensM.lc10a);
  pushArr(mPoiIdx, mPoiRate, mL, MG.vAB3, sensM.vab3);
  pushArr(mPoiIdx, mPoiRate, mL, MG.P1_strict, sensM.p1);
  pushArr(mPoiIdx, mPoiRate, mL, MG.DA1_lPN, sensM.cva);
  pushArr(mPoiIdx, mPoiRate, mL, MG.DNge035, sensM.dnSong);
  pushArr(mPoiIdx, mPoiRate, mL, MG.DNpe050, sensM.dnSong);
  pushArr(mPoiIdx, mPoiRate, mL, MG.LPLC2, sensM.loom);
  pushArr(mPoiIdx, mPoiRate, mL, MG.LC4, sensM.loom);
  pushArr(mPoiIdx, mPoiRate, mL, MG.LB3bc_sugar, sensM.sugar);
  pushArr(mPoiIdx, mPoiRate, mL, MG.LB1ad_bitter, sensM.bitter);
  pushArr(mPoiIdx, mPoiRate, mL, MG.BM_InOm, sensM.dustEye);
  pushArr(mPoiIdx, mPoiRate, mL, MG.JO_groom, sensM.dustAnt);

  fBrain.resetWindow();
  mBrain.resetWindow();
  const winSteps = 200; // 20 ms simulated per tick (keeps 60 FPS smooth on both brains!)
  for (let s = 0; s < winSteps; s++) {
    const rec = (s % 4) === 0;
    fBrain.step(fPoiIdx, fPoiRate, fL.n, rec);
    mBrain.step(mPoiIdx, mPoiRate, mL.n, rec);
  }

  const winS = (winSteps * 0.1) * 1e-3;
  const fRaw = fBrain.getRatesHz(winS);
  const mRaw = mBrain.getRatesHz(winS);
  const alpha = 0.25;
  for (const [k, v] of Object.entries(fRaw)) {
    const nxt = (fEma[k] || 0) * (1 - alpha) + v * alpha;
    fEma[k] = nxt < 0.05 ? 0 : nxt;
  }
  for (const [k, v] of Object.entries(mRaw)) {
    const nxt = (mEma[k] || 0) * (1 - alpha) + v * alpha;
    mEma[k] = nxt < 0.05 ? 0 : nxt;
  }

  const now = performance.now();
  const dtWall = Math.max(1e-4, (now - lastWall) * 1e-3);
  lastWall = now;
  simMs += winSteps * 0.1;

  self.postMessage({
    type: 'tick',
    simMs,
    rt: winS / dtWall,
    female: { rates: { ...fEma }, spikes: fBrain.spikeAccum.slice(0, 500), edges: fBrain.edgeAccum.slice(0, 180) },
    male: { rates: { ...mEma }, spikes: mBrain.spikeAccum.slice(0, 500), edges: mBrain.edgeAccum.slice(0, 180) },
  });

  timer = setTimeout(stepLoop, 18); // ~35-45 Hz brain telemetry updates, zero UI lag
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.cmd === 'init') {
    try {
      const [fr, mr] = await Promise.all([fetch(m.femaleUrl), fetch(m.maleUrl)]);
      if (!fr.ok) throw new Error(`HTTP ${fr.status} loading female brain`);
      if (!mr.ok) throw new Error(`HTTP ${mr.status} loading male brain`);
      const [fb, mb] = await Promise.all([fr.arrayBuffer(), mr.arrayBuffer()]);
      fConn = DualSubConnectome.fromArrayBuffer(fb);
      mConn = DualSubConnectome.fromArrayBuffer(mb);
      fBrain = new DualBrainInstance(fConn, 101);
      mBrain = new DualBrainInstance(mConn, 202);
      lastWall = performance.now();
      self.postMessage({
        type: 'ready',
        female: {
          nNeurons: fConn.nNeurons,
          nEdges: fConn.nEdges,
          pos3d: fConn.pos3d,
          roleTag: fConn.roleTag,
          tracked: fConn.tracked,
        },
        male: {
          nNeurons: mConn.nNeurons,
          nEdges: mConn.nEdges,
          pos3d: mConn.pos3d,
          roleTag: mConn.roleTag,
          tracked: mConn.tracked,
        },
      });
      if (timer) clearTimeout(timer);
      running = true;
      stepLoop();
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err) });
    }
    return;
  }
  if (m.cmd === 'sensory') {
    if (m.female) Object.assign(sensF, m.female);
    if (m.male) Object.assign(sensM, m.male);
  } else if (m.cmd === 'reset') {
    if (fBrain) fBrain.reset();
    if (mBrain) mBrain.reset();
    for (const k of Object.keys(fEma)) fEma[k] = 0;
    for (const k of Object.keys(mEma)) mEma[k] = 0;
  } else if (m.cmd === 'pause') {
    running = !m.value;
    if (running) {
      lastWall = performance.now();
      stepLoop();
    }
  }
};
