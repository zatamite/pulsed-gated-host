// brainWorker.js — Real FlyWire v783 Sub-Connectome Web Worker (8.8K neurons, 62,261 plastic edges)
// Matches fly_brain_engine.cpp physics, closed MBON->Steering loop, and 1.5s phasic Bitter PPL1 burst.

import { SubConnectome, EventDrivenSubBrain } from './brainEngine.js';
import {
  encodeFlyBrain,
  decodeFlyBrain,
  idbSaveFlyBrain,
  idbLoadFlyBrain,
  idbClearFlyBrain,
} from './brainPersistence.js';

let conn = null;
let brain = null;
let loopTimer = null;
let lastAutoSaveWallMs = 0;
let sleepReplayActive = false;
let sleepReplayCancel = false;

// Mirror of FlyState in fly_brain_engine.cpp
const state = {
  x: 0, y: 0, z: 0, heading: 0, speed: 0, proboscis: 0,
  lh1X: 28, lh1Y: 0, lh2X: -28, lh2Y: 0,
  swapped: false, washActive: false, washRemainingMs: 0,
  reflexMode: 0, reflexTimerMs: 0,
  sugarVol: 1.0, respawnTimerMs: 0, mealsEaten: 0, feeding: false,
  energy: 1.0, health: 1.0, alive: true, deathCause: '', survivalSec: 0,
  flying: false, flightMs: 0, flightDurMs: 1100, flightPeakMm: 15,
  flightVx: 0, flightVy: 0, flightCooldownMs: 0, bitterCooldownMs: 0,
  behavior: 'walk', boutTimerMs: 1200, groomTimerMs: 0, retreatTimerMs: 0,
  gfBurstMs: 0, groomHz: 0, mdnHz: 0, prevWash: false,
  // v5.0 Arc 5 + Arc 7A/7B GO circuit state
  shadowMs: 0, shadowTotalMs: 650, dustMode: '',
  emaDnp01: 0, emaDnp04: 0, emaAdn1: 0, emaDng11: 0,
  // v2.2 Phasic neuromodulator consolidation bursts + exploratory casting
  bitterBurstMs: 0, bitterOdorId: 0,
  sugarBurstMs: 0, sugarOdorId: 0,
  castPhase: 0,
  // v3.0 Arc 3A Compass / Goal-Memory (EPG + FC2 + FB1H) & Visual Cue Offset (10B)
  compassOffsetDeg: 0,
  fc2GoalDeg: null,
  fc2GoalStrength: 0,
  simMs: 0, paused: false,
};

// Reusable POI buffers (zero per-step allocations)
const poiIdx = new Int32Array(2048);
const poiRate = new Float32Array(2048);
let poiLen = 0;

function cosBump(col, centerDeg, peakHz, baseHz = 2.0) {
  const rad = ((col * 45 - centerDeg) * Math.PI) / 180;
  return baseHz + (peakHz - baseHz) * Math.pow(0.5 * (1 + Math.cos(rad)), 2);
}

function pushPoiArr(arr, hz) {
  if (hz <= 0.5) return;
  for (let i = 0; i < arr.length && poiLen < poiIdx.length; i++) {
    poiIdx[poiLen] = arr[i];
    poiRate[poiLen] = hz;
    poiLen++;
  }
}

function launchFlight(tx, ty, durMs, peakMm) {
  state.flying = true;
  state.flightMs = 0;
  state.flightDurMs = durMs;
  state.flightPeakMm = peakMm;
  const dx = tx - state.x, dy = ty - state.y;
  const d = Math.max(1.0, Math.hypot(dx, dy));
  const travel = Math.max(20.0, Math.min(44.0, d));
  state.flightVx = (dx / d) * travel / (durMs / 1000.0);
  state.flightVy = (dy / d) * travel / (durMs / 1000.0);
  state.heading = Math.atan2(dy, dx);
  state.flightCooldownMs = 4200;
}

function spawnSugar() {
  for (let tries = 0; tries < 24; tries++) {
    const ang = brain.rng.uniform01() * 2.0 * Math.PI;
    const rad = 18.0 + brain.rng.uniform01() * 32.0;
    const nx = Math.cos(ang) * rad;
    const ny = Math.sin(ang) * rad;
    const dFly = Math.hypot(nx - state.x, ny - state.y);
    const px = state.swapped ? state.lh1X : state.lh2X;
    const py = state.swapped ? state.lh1Y : state.lh2Y;
    if (dFly >= 24.0 && Math.hypot(nx - px, ny - py) >= 26.0) {
      if (state.swapped) { state.lh2X = nx; state.lh2Y = ny; }
      else { state.lh1X = nx; state.lh1Y = ny; }
      break;
    }
  }
  state.sugarVol = 1.0;
  state.respawnTimerMs = 0;
}

function resetAll() {
  brain.resetAll();
  Object.assign(state, {
    x: 0, y: 0, z: 0, heading: 0, speed: 0, proboscis: 0,
    lh1X: 28, lh1Y: 0, lh2X: -28, lh2Y: 0,
    swapped: false, washActive: false, washRemainingMs: 0,
    reflexMode: 0, reflexTimerMs: 0, simMs: 0,
    sugarVol: 1.0, respawnTimerMs: 0, mealsEaten: 0, feeding: false,
    energy: 1.0, health: 1.0, alive: true, deathCause: '', survivalSec: 0,
    flying: false, flightMs: 0, flightCooldownMs: 0, bitterCooldownMs: 0,
    behavior: 'walk', groomTimerMs: 0, retreatTimerMs: 0, gfBurstMs: 0,
    boutTimerMs: 1200, prevWash: false,
    bitterBurstMs: 0, bitterOdorId: 0, sugarBurstMs: 0, sugarOdorId: 0, castPhase: 0,
    shadowMs: 0, dustMode: '', emaDnp01: 0, emaDnp04: 0, emaAdn1: 0, emaDng11: 0,
    compassOffsetDeg: 0, fc2GoalDeg: null, fc2GoalStrength: 0,
    paused: false,
  });
}

function reviveKeepBrain() {
  brain.resetActivityOnly();
  Object.assign(state, {
    x: 0, y: 0, z: 0, heading: 0, speed: 0, proboscis: 0,
    washActive: false, washRemainingMs: 0,
    reflexMode: 0, reflexTimerMs: 0,
    sugarVol: 1.0, respawnTimerMs: 0, feeding: false,
    energy: 1.0, health: 1.0, alive: true, deathCause: '',
    flying: false, flightMs: 0, flightVx: 0, flightVy: 0,
    flightCooldownMs: 0, bitterCooldownMs: 0,
    behavior: 'walk', groomTimerMs: 0, retreatTimerMs: 0, gfBurstMs: 0,
    boutTimerMs: 1200, prevWash: false,
    bitterBurstMs: 0, bitterOdorId: 0, sugarBurstMs: 0, sugarOdorId: 0,
    shadowMs: 0, dustMode: '', emaDnp01: 0, emaDnp04: 0, emaAdn1: 0, emaDng11: 0,
    paused: false,
  });
}

function buildSnapshotBuffer() {
  const cxArr = (conn?.cxPlasticReady && brain?.cxWPlastic?.length)
    ? Array.from(brain.cxWPlastic, (v) => Math.round(v * 10000) / 10000)
    : null;
  return encodeFlyBrain(
    {
      savedAt: Date.now(),
      gateMode: brain.gateMode,
      jitterFrac: brain.jitterFrac,
      rngState: brain.rng.s >>> 0,
      cxWeights: cxArr,
      state: {
        x: state.x, y: state.y, z: state.z, heading: state.heading,
        lh1X: state.lh1X, lh1Y: state.lh1Y, lh2X: state.lh2X, lh2Y: state.lh2Y,
        swapped: state.swapped,
        sugarVol: state.sugarVol, respawnTimerMs: state.respawnTimerMs,
        mealsEaten: state.mealsEaten,
        energy: state.energy, health: state.health,
        alive: state.alive, deathCause: state.deathCause,
        survivalSec: state.survivalSec, simMs: state.simMs,
        castPhase: state.castPhase,
        compassOffsetDeg: state.compassOffsetDeg,
      },
      brainTraces: {
        rPamDan: brain.rPamDan,
        rPpl1Dan: brain.rPpl1Dan,
        dPamSlow: brain.dPamSlow,
        dPpl1Slow: brain.dPpl1Slow,
        fb1hBaseHz: brain.fb1hBaseHz,
      },
    },
    brain.wPlastic
  );
}

function runArc3BWakeReplayIfEnabled(_sleptSec) {
  // Zero-bypass rule: connectome-routed gamma->alpha/beta consolidation is pre-registered for Arc 4.
}

function fillUnlabeledOdorPoi(odorWhich) {
  const G = conn.groups;
  poiLen = 0;
  if (odorWhich === 1) {
    pushPoiArr(G.lh1_l, 150.0);
    pushPoiArr(G.lh1_r, 150.0);
  } else {
    pushPoiArr(G.lh2_l, 150.0);
    pushPoiArr(G.lh2_r, 150.0);
  }
}

function startSleepReplayAndSave() {
  if (!brain || !conn || !state.alive || sleepReplayActive) return;
  const canReplay = !!(conn.cxReady && conn.plLobe && conn.groups.dpm?.length && conn.groups.mbon11?.length);
  if (!canReplay) {
    state.paused = true;
    const snap = buildSnapshotBuffer();
    idbSaveFlyBrain(snap).then(() => {
      lastAutoSaveWallMs = performance.now();
      const mem = brain.computeOdorMemory();
      self.postMessage({ type: 'saved', savedAt: Date.now(), drift: brain.computeRelDrift(), meals: state.mealsEaten, mem1: mem.mem1, mem2: mem.mem2, sleepPause: true, replay: { ran: false } });
    }).catch((err) => self.postMessage({ type: 'save_error', message: String(err) }));
    return;
  }

  sleepReplayActive = true;
  sleepReplayCancel = false;
  const isV4 = !!conn.v4Ready;
  const lobeBefore = brain.computeOdorMemoryByLobe();
  const prevAplGain = brain.aplGain;
  const schedule = isV4
    ? [
        { odor: 1, label: 'Settle O1', steps: 4000, plastic: false },
        { odor: 2, label: 'Settle O2', steps: 4000, plastic: false },
        { odor: 1, label: 'Consolidate O1', steps: 8000, plastic: true },
        { odor: 2, label: 'Consolidate O2', steps: 8000, plastic: true },
        { odor: 2, label: 'Consolidate O2', steps: 8000, plastic: true },
        { odor: 1, label: 'Consolidate O1', steps: 8000, plastic: true },
      ]
    : [
        { odor: 1, label: 'Odor 1 Replay', steps: 6000, plastic: false },
        { odor: 2, label: 'Odor 2 Replay', steps: 6000, plastic: false },
      ];
  const totalSteps = schedule.reduce((a, b) => a + b.steps, 0);
  const chunkSteps = 1000; // 100 ms sim per UI yield
  let doneSteps = 0;
  let segIdx = 0;
  let segPos = 0;
  let baselineLocked = false;
  let sumDpm = 0, sumM11 = 0, sumPamAb = 0, sumPpl1Ab = 0;
  const sumM11ByOdor = { 1: 0, 2: 0 };
  const stepsByOdor = { 1: 0, 2: 0 };

  if (isV4) brain.beginSleepConsolidation();
  else brain.setAplGain(0.0005);
  brain.resetWindowCounters();

  const finish = async (cancelled) => {
    if (isV4) brain.endSleepConsolidation();
    else { brain.setAplGain(prevAplGain); brain.resetActivityOnly(); }
    sleepReplayActive = false;
    sleepReplayCancel = false;
    if (cancelled) {
      state.paused = false;
      const lobeMem = brain.computeOdorMemoryByLobe();
      self.postMessage({ type: 'sleep_cancelled', lobeMem });
      return;
    }
    state.paused = true;
    const lobeMem = brain.computeOdorMemoryByLobe();
    const nDpm = Math.max(1, conn.groups.dpm.length);
    const nM11 = Math.max(1, conn.groups.mbon11.length);
    const nPa = Math.max(1, conn.groups.pam_ab_strict?.length || 1);
    const nPl = Math.max(1, conn.groups.ppl1_ab_strict?.length || 1);
    const totalS = totalSteps * 0.0001;
    const dpmHz = sumDpm / (totalS * nDpm);
    const m11Hz = sumM11 / (totalS * nM11);
    const pamAbHz = sumPamAb / (totalS * nPa);
    const ppl1AbHz = sumPpl1Ab / (totalS * nPl);
    const m11Odor1Hz = sumM11ByOdor[1] / (Math.max(1, stepsByOdor[1]) * 0.0001 * nM11);
    const m11Odor2Hz = sumM11ByOdor[2] / (Math.max(1, stepsByOdor[2]) * 0.0001 * nM11);
    const mem = brain.computeOdorMemory();
    try {
      const snap = buildSnapshotBuffer();
      await idbSaveFlyBrain(snap);
      lastAutoSaveWallMs = performance.now();
      self.postMessage({
        type: 'saved',
        savedAt: Date.now(),
        drift: brain.computeRelDrift(),
        meals: state.mealsEaten,
        mem1: mem.mem1,
        mem2: mem.mem2,
        sleepPause: true,
        replay: {
          ran: true,
          mode: isV4 ? 'arc4_dan_ab_consolidation' : 'audit_only',
          dpmHz,
          mbon11Hz: m11Hz,
          pamAbHz,
          ppl1AbHz,
          m11Odor1Hz,
          m11Odor2Hz,
          abSleepUpdates: brain.abSleepUpdates || 0,
          lobeBefore,
          lobeMem,
        },
      });
    } catch (err) {
      self.postMessage({ type: 'save_error', message: String(err) });
    }
  };

  const runChunk = () => {
    if (sleepReplayCancel) { finish(true); return; }
    let stepsLeft = chunkSteps;
    brain.resetWindowCounters();
    while (stepsLeft > 0 && segIdx < schedule.length) {
      const seg = schedule[segIdx];
      if (isV4 && seg.plastic && !baselineLocked) {
        brain.lockSleepBaseline();
        baselineLocked = true;
      }
      if (segPos === 0) {
        fillUnlabeledOdorPoi(seg.odor);
        if (!isV4) brain.resetActivityOnly();
      }
      const take = Math.min(stepsLeft, seg.steps - segPos);
      const d0 = brain.cntDpm, m0 = brain.cntMbon11;
      const pa0 = brain.cntPamAb || 0, pl0 = brain.cntPpl1Ab || 0;
      for (let k = 0; k < take; k++) {
        if (isV4) brain.stepSleepConsolidate(poiIdx, poiRate, poiLen, seg.plastic, (k % 25) === 0);
        else brain.stepOfflineReplay(poiIdx, poiRate, poiLen, (k % 25) === 0);
      }
      const dm = brain.cntMbon11 - m0;
      sumDpm += brain.cntDpm - d0;
      sumM11 += dm;
      sumPamAb += (brain.cntPamAb || 0) - pa0;
      sumPpl1Ab += (brain.cntPpl1Ab || 0) - pl0;
      sumM11ByOdor[seg.odor] += dm;
      stepsByOdor[seg.odor] += take;
      segPos += take;
      doneSteps += take;
      stepsLeft -= take;
      if (segPos >= seg.steps) { segIdx++; segPos = 0; }
    }
    const chunkS = Math.max(1e-4, chunkSteps * 0.0001);
    const s2f = conn.subToFull;
    const spikes = new Array(brain.spikeAccum.length);
    for (let i = 0; i < brain.spikeAccum.length; i++) spikes[i] = s2f[brain.spikeAccum[i]];
    const rewired = new Array(brain.rewiredAccum.length);
    for (let i = 0; i < brain.rewiredAccum.length; i++) {
      const rw = brain.rewiredAccum[i];
      rewired[i] = [s2f[rw[0]], s2f[rw[1]], rw[2]];
    }
    self.postMessage({
      type: 'sleep_progress',
      mode: isV4 ? 'arc4_dan_ab_consolidation' : 'audit_only',
      pct: Math.min(100, Math.round((doneSteps / totalSteps) * 100)),
      phase: segIdx < schedule.length ? schedule[segIdx].label : 'Saving',
      dpmHz: brain.cntDpm / (chunkS * Math.max(1, conn.groups.dpm.length)),
      mbon11Hz: brain.cntMbon11 / (chunkS * Math.max(1, conn.groups.mbon11.length)),
      pamAbHz: (brain.cntPamAb || 0) / (chunkS * Math.max(1, conn.groups.pam_ab_strict?.length || 1)),
      ppl1AbHz: (brain.cntPpl1Ab || 0) / (chunkS * Math.max(1, conn.groups.ppl1_ab_strict?.length || 1)),
      lobeMem: brain.computeOdorMemoryByLobe(),
      rewired,
      spikes,
    });
    if (segIdx < schedule.length) setTimeout(runChunk, 0);
    else finish(false);
  };

  setTimeout(runChunk, 0);
}

function applySnapshotBuffer(buf) {
  const { meta, wPlastic } = decodeFlyBrain(buf, conn.nPlasticEdges);
  const s = meta.state || {};
  const tr = meta.brainTraces || {};

  brain.resetActivityOnly();
  brain.wPlastic.set(wPlastic);
  if (['local', 'global', 'nogate', 'frozen'].includes(meta.gateMode)) {
    brain.gateMode = meta.gateMode;
  }
  if (Number.isFinite(meta.jitterFrac)) {
    brain.jitterFrac = Math.max(0, Math.min(0.5, Number(meta.jitterFrac)));
  }
  if (Number.isFinite(meta.rngState)) {
    brain.rng.s = (meta.rngState >>> 0) || 42;
  }
  brain.rPamDan = Number.isFinite(tr.rPamDan) ? tr.rPamDan : 0;
  brain.rPpl1Dan = Number.isFinite(tr.rPpl1Dan) ? tr.rPpl1Dan : 0;
  brain.dPamSlow = Number.isFinite(tr.dPamSlow) ? tr.dPamSlow : 0;
  brain.dPpl1Slow = Number.isFinite(tr.dPpl1Slow) ? tr.dPpl1Slow : 0;
  if (Number.isFinite(tr.fb1hBaseHz)) brain.fb1hBaseHz = tr.fb1hBaseHz;
  if (conn.cxPlasticReady && Array.isArray(meta.cxWeights) && meta.cxWeights.length === conn.nCxPlasticEdges) {
    brain.cxWPlastic.set(meta.cxWeights);
  }
  brain.snapshotAbAnchors();
  state.compassOffsetDeg = Number.isFinite(s.compassOffsetDeg) ? s.compassOffsetDeg : 0;

  const alive = s.alive !== false;
  Object.assign(state, {
    x: Number.isFinite(s.x) ? s.x : 0,
    y: Number.isFinite(s.y) ? s.y : 0,
    z: 0,
    heading: Number.isFinite(s.heading) ? s.heading : 0,
    speed: 0,
    proboscis: 0,
    lh1X: Number.isFinite(s.lh1X) ? s.lh1X : 28,
    lh1Y: Number.isFinite(s.lh1Y) ? s.lh1Y : 0,
    lh2X: Number.isFinite(s.lh2X) ? s.lh2X : -28,
    lh2Y: Number.isFinite(s.lh2Y) ? s.lh2Y : 0,
    swapped: !!s.swapped,
    washActive: false,
    washRemainingMs: 0,
    reflexMode: 0,
    reflexTimerMs: 0,
    sugarVol: Number.isFinite(s.sugarVol) ? Math.max(0, Math.min(1, s.sugarVol)) : 1.0,
    respawnTimerMs: Number.isFinite(s.respawnTimerMs) ? Math.max(0, s.respawnTimerMs) : 0,
    mealsEaten: Number.isFinite(s.mealsEaten) ? Math.max(0, Math.floor(s.mealsEaten)) : 0,
    feeding: false,
    energy: Number.isFinite(s.energy) ? Math.max(0, Math.min(1, s.energy)) : 1.0,
    health: Number.isFinite(s.health) ? Math.max(0, Math.min(1, s.health)) : 1.0,
    alive,
    deathCause: alive ? '' : String(s.deathCause || 'starvation'),
    survivalSec: Number.isFinite(s.survivalSec) ? Math.max(0, s.survivalSec) : 0,
    flying: false,
    flightMs: 0,
    flightVx: 0,
    flightVy: 0,
    flightCooldownMs: 0,
    bitterCooldownMs: 0,
    behavior: alive ? 'pause' : 'dead',
    boutTimerMs: 900,
    groomTimerMs: 0,
    retreatTimerMs: 0,
    gfBurstMs: 0,
    prevWash: false,
    bitterBurstMs: 0,
    bitterOdorId: 0,
    sugarBurstMs: 0,
    sugarOdorId: 0,
    castPhase: Number.isFinite(s.castPhase) ? s.castPhase : 0,
    simMs: Number.isFinite(s.simMs) ? Math.max(0, s.simMs) : 0,
  });

  const savedAt = Number.isFinite(meta.savedAt) ? meta.savedAt : Date.now();
  const sleptSec = Math.max(0, (Date.now() - savedAt) / 1000.0);
  runArc3BWakeReplayIfEnabled(sleptSec);

  const mem = brain.computeOdorMemory();
  return {
    sleptSec,
    meals: state.mealsEaten,
    drift: brain.computeRelDrift(),
    mem1: mem.mem1,
    mem2: mem.mem2,
    gateMode: brain.gateMode,
    jitterFrac: brain.jitterFrac,
    alive: state.alive,
    cause: state.deathCause,
    surv_s: state.survivalSec,
    energy: state.energy,
    health: state.health,
  };
}

function fireAutoSave() {
  if (!brain || !conn || !state.alive) return;
  try {
    const buf = buildSnapshotBuffer();
    idbSaveFlyBrain(buf).catch(() => {});
  } catch {
    // Non-fatal: keep simulation running even if browser storage is unavailable
  }
}

let lastWallMs = performance.now();
const WIN_STEPS = 250; // 25 ms sim window per tick

function stepLoop() {
  if (!brain) return;
  if (state.paused || sleepReplayActive) {
    lastWallMs = performance.now();
    loopTimer = setTimeout(stepLoop, 30);
    return;
  }

  const G = conn.groups;
  brain.resetWindowCounters();

  // Bilateral antennae (2.5 mm forward, ±1.5 mm lateral)
  const antDx = Math.cos(state.heading) * 2.5;
  const antDy = Math.sin(state.heading) * 2.5;
  const latX = -Math.sin(state.heading) * 1.5;
  const latY = Math.cos(state.heading) * 1.5;
  const lx = state.x + antDx + latX, ly = state.y + antDy + latY;
  const rx = state.x + antDx - latX, ry = state.y + antDy - latY;

  const plume = (px, py, ox, oy) => {
    const dx = px - ox, dy = py - oy;
    return Math.exp(-(dx * dx + dy * dy) / (2 * 22.0 * 22.0));
  };
  let c1L = plume(lx, ly, state.lh1X, state.lh1Y);
  let c1R = plume(rx, ry, state.lh1X, state.lh1Y);
  let c2L = plume(lx, ly, state.lh2X, state.lh2Y);
  let c2R = plume(rx, ry, state.lh2X, state.lh2Y);

  // Residual odor floor during phasic post-contact consolidation burst so KC eligibility overlaps DAN!
  if (state.bitterBurstMs > 0) {
    if (state.bitterOdorId === 1) { c1L = Math.max(c1L, 0.42); c1R = Math.max(c1R, 0.42); }
    else if (state.bitterOdorId === 2) { c2L = Math.max(c2L, 0.42); c2R = Math.max(c2R, 0.42); }
  }
  if (state.sugarBurstMs > 0) {
    if (state.sugarOdorId === 1) { c1L = Math.max(c1L, 0.42); c1R = Math.max(c1R, 0.42); }
    else if (state.sugarOdorId === 2) { c2L = Math.max(c2L, 0.42); c2R = Math.max(c2R, 0.42); }
  }

  const mouthX = state.x + Math.cos(state.heading) * 3.0;
  const mouthY = state.y + Math.sin(state.heading) * 3.0;
  const rewX = state.swapped ? state.lh2X : state.lh1X;
  const rewY = state.swapped ? state.lh2Y : state.lh1Y;
  const punX = state.swapped ? state.lh1X : state.lh2X;
  const punY = state.swapped ? state.lh1Y : state.lh2Y;
  const hasSugar = state.sugarVol > 0.001;
  const inSugar = state.alive && hasSugar && !state.flying && Math.hypot(mouthX - rewX, mouthY - rewY) < 5.0;
  const inBitter = state.alive && !state.flying && Math.hypot(mouthX - punX, mouthY - punY) < 5.8;

  poiLen = 0;
  if (state.alive) {
    const baseOdor = 12.0;
    const gainOdor = 165.0;
    const s1Scale = (!state.swapped && !hasSugar && state.sugarBurstMs <= 0) ? 0.05 : 1.0;
    const s2Scale = (state.swapped && !hasSugar && state.sugarBurstMs <= 0) ? 0.05 : 1.0;
    pushPoiArr(G.lh1_l, (baseOdor + gainOdor * c1L) * s1Scale);
    pushPoiArr(G.lh1_r, (baseOdor + gainOdor * c1R) * s1Scale);
    pushPoiArr(G.lh2_l, (baseOdor + gainOdor * c2L) * s2Scale);
    pushPoiArr(G.lh2_r, (baseOdor + gainOdor * c2R) * s2Scale);

    if (state.washActive) {
      pushPoiArr(G.blended_dist, 130.0);
      pushPoiArr(G.ppl1_dan, 35.0);
    }

    const giveSugar = (state.reflexMode === 1 || state.reflexMode === 3) || inSugar || state.sugarBurstMs > 0;
    const giveBitter = (state.reflexMode === 2 || state.reflexMode === 3) || inBitter || state.bitterBurstMs > 0;
    if (giveSugar) {
      if (state.reflexMode === 1 || state.reflexMode === 3 || inSugar) pushPoiArr(G.sugar_grn, 200.0);
      pushPoiArr(G.pam_dan, inSugar ? 120.0 : 115.0);
    }
    if (giveBitter) {
      if (state.reflexMode === 2 || state.reflexMode === 3 || inBitter) pushPoiArr(G.bitter_grn, 200.0);
      pushPoiArr(G.ppl1_dan, inBitter ? 125.0 : 120.0);
    }
    if (state.behavior === 'groom_head' || state.behavior === 'groom_wings' || state.behavior === 'groom_ant') {
      if (brain.v5Ready && state.dustMode === 'eye') pushPoiArr(G.bm_eye_top, 120.0);
      else if (brain.v5Ready && state.dustMode === 'ant') pushPoiArr(G.jo_groom_top, 120.0);
      else pushPoiArr(G.jo_ce, 180.0);
    }
    else if (state.behavior === 'retreat') pushPoiArr(G.mdn, 180.0);
    else if (state.gfBurstMs > 0) pushPoiArr(G.gf, 220.0);
    else if (state.behavior === 'walk') pushPoiArr(G.p9, 110.0);

    // v5.0 Arc 5 + 7A/7B Real Predator Shadow Looming (LPLC2 + LC4 -> DNp01/04 + 3-hop MN9 abort!)
    if (brain.v5Ready && state.shadowMs > 0) {
      pushPoiArr(G.lplc2_l, 150.0);
      pushPoiArr(G.lc4_l, 150.0);
    }

    // v4.0 Arc 4 Live Central Complex: ZERO direct FC2 Poisson!
    // EPG(heading + cue offset), contact PFNd/hDeltaB, uniform tonic_g=2.2 on hDelta_ab -> real 839 plastic edges -> FC2AB!
    if (conn.cxReady) {
      const hDeg = (state.heading * 180) / Math.PI + state.compassOffsetDeg;
      for (let col = 0; col < 8; col++) {
        pushPoiArr(G[`epg_c${col}`], cosBump(col, hDeg, 120.0, 2.0));
        if (conn.cxPlasticReady) {
          if (inSugar || inBitter) {
            pushPoiArr(G[`pfnd_c${col}`], cosBump(col, hDeg, 140.0, 0.0));
            pushPoiArr(G[`hdeltab_c${col}`], cosBump(col, hDeg, 240.0, 0.0));
          }
        } else if (state.fc2GoalDeg !== null && state.fc2GoalStrength > 0.05) {
          pushPoiArr(G[`fc2ab_c${col}`], cosBump(col, state.fc2GoalDeg + state.compassOffsetDeg, 115.0 * state.fc2GoalStrength, 2.0));
        }
      }
      brain.tonicHdab = (conn.cxPlasticReady && !state.flying && state.alive) ? 2.2 : 0.0;
    }
  }

  const inContactCx = !!(inSugar || inBitter || state.sugarBurstMs > 0 || state.bitterBurstMs > 0);
  for (let s = 0; s < WIN_STEPS; s++) {
    brain.step(poiIdx, poiRate, poiLen, state.alive, (s % 5) === 0);
    if (conn.cxPlasticReady && state.alive && inContactCx && (s + 1) % 100 === 0) {
      brain.updateCxGoalWeights(true, 0.08);
    }
  }

  const nowWall = performance.now();
  const dtWallS = Math.max(1e-4, (nowWall - lastWallMs) / 1000.0);
  const wallMs = Math.min(dtWallS * 1000.0, 250.0);
  lastWallMs = nowWall;

  const winMs = WIN_STEPS * brain.dt;
  const winS = winMs / 1000.0;
  const mn9 = brain.cntMn9 / winS;
  const dl = brain.cntDna02L / winS;
  const dr = brain.cntDna02R / winS;
  const spHz = brain.cntSpeedDn / (winS * Math.max(1, G.speed_dn.length));
  const pamHz = brain.cntPamDan / (winS * Math.max(1, G.pam_dan.length));
  const ppl1Hz = brain.cntPpl1Dan / (winS * Math.max(1, G.ppl1_dan.length));
  const mpHz = brain.cntMbonPam / (winS * Math.max(1, G.mbon_pam.length));
  const mlHz = brain.cntMbonPpl1 / (winS * Math.max(1, G.mbon_ppl1.length));
  let kcAct = 0;
  for (let i = 0; i < G.kc.length; i++) kcAct += brain.kcFiredWin[G.kc[i]];
  const drift = brain.computeRelDrift();
  const meanG = brain.cntGateSamples > 0 ? brain.sumGateMbon / brain.cntGateSamples : 0;
  const dwVal = brain.dwAccum;
  const grHz = brain.cntGroomDn / (winS * Math.max(1, G.groom_dn.length));
  const mdHz = brain.cntMdn / (winS * Math.max(1, G.mdn.length));
  const dnp01Hz = brain.v5Ready ? brain.cntDnp01 / (winS * Math.max(1, G.dnp01_l.length)) : 0;
  const dnp04Hz = brain.v5Ready ? brain.cntDnp04 / (winS * Math.max(1, G.dnp04_l.length)) : 0;
  const adn1Hz = brain.v5Ready ? brain.cntAdn1 / (winS * Math.max(1, G.adn1.length)) : 0;
  const dng11Hz = brain.v5Ready ? brain.cntDng11 / (winS * Math.max(1, G.dng11.length)) : 0;
  const emaAlpha = 0.30;
  state.emaDnp01 = state.emaDnp01 * (1 - emaAlpha) + dnp01Hz * emaAlpha;
  state.emaDnp04 = state.emaDnp04 * (1 - emaAlpha) + dnp04Hz * emaAlpha;
  state.emaAdn1 = state.emaAdn1 * (1 - emaAlpha) + adn1Hz * emaAlpha;
  state.emaDng11 = state.emaDng11 * (1 - emaAlpha) + dng11Hz * emaAlpha;
  if (state.emaDnp01 < 0.1) state.emaDnp01 = 0;
  if (state.emaDnp04 < 0.1) state.emaDnp04 = 0;
  if (state.emaAdn1 < 0.1) state.emaAdn1 = 0;
  if (state.emaDng11 < 0.1) state.emaDng11 = 0;
  const mem = brain.computeOdorMemory();
  const cxData = conn.cxReady ? brain.decodeCompass(winS) : null;
  const lobeMem = conn.plLobe ? brain.computeOdorMemoryByLobe() : null;

  // Arc 4 Zero-Bridge FC2 goal telemetry (real 839 hDelta_ab -> FC2AB spikes when cxPlasticReady!)
  if (conn.cxReady && cxData && state.alive) {
    if (conn.cxPlasticReady) {
      if (!inContactCx && cxData.fb1hHz > 0.5) {
        brain.fb1hBaseHz = brain.fb1hBaseHz * 0.96 + cxData.fb1hHz * 0.04;
      }
      state.fc2GoalDeg = cxData.fc2R > 0.08 ? cxData.fc2Deg : null;
      state.fc2GoalStrength = cxData.fc2R;
    } else {
      if (inSugar || state.sugarBurstMs > 0) {
        if (cxData.fb1hHz < 18.0 || inSugar) {
          state.fc2GoalDeg = (Math.atan2(rewY - state.y, rewX - state.x) * 180) / Math.PI;
          state.fc2GoalStrength = Math.min(1.0, state.fc2GoalStrength + winS * 1.4);
        }
      } else if (inBitter || state.bitterBurstMs > 0) {
        if (cxData.fb1hHz > 25.0 || inBitter) {
          state.fc2GoalDeg = (Math.atan2(state.y - punY, state.x - punX) * 180) / Math.PI;
          state.fc2GoalStrength = Math.min(1.0, Math.max(state.fc2GoalStrength, 0.7));
        }
      } else if (state.fc2GoalStrength > 0) {
        state.fc2GoalStrength = Math.max(0.0, state.fc2GoalStrength - winS * 0.015);
      }
    }
  }

  // Closed-loop steering: innate LHPV10b1->DNa02 + LEARNED MBON opponent steering + weak-odor casting
  const biasHz = 17.25 * Math.max(c1L, c1R) + 7.88 * Math.max(c2L, c2R);
  const steerInnate = ((dl - dr) - biasHz) / 40.0 * 1.0;
  const steerMbon = (mem.mem1 * (c1L - c1R) + mem.mem2 * (c2L - c2R)) * 28.0;
  const odorPeak = Math.max(c1L, c1R, c2L, c2R);
  state.castPhase += winS * 1.9;
  const castTurn = odorPeak < 0.25 ? Math.sin(state.castPhase) * 0.45 * (1.0 - odorPeak / 0.25) : 0;
  const turnRate = Math.max(-1.6, Math.min(1.6, steerInnate + steerMbon + castTurn));

  // Timers (wall-clock for intuitive UX)
  if (state.washActive) {
    state.washRemainingMs -= wallMs;
    if (state.washRemainingMs <= 0) { state.washActive = false; state.washRemainingMs = 0; }
  }
  if (state.prevWash && !state.washActive && state.alive && !state.flying) {
    state.behavior = 'groom_head'; state.groomTimerMs = 2400;
  }
  state.prevWash = state.washActive;
  if (state.gfBurstMs > 0) state.gfBurstMs = Math.max(0, state.gfBurstMs - wallMs);
  if (state.shadowMs > 0) {
    state.shadowMs = Math.max(0, state.shadowMs - wallMs);
    if (dnp01Hz > 50 && state.alive && !state.flying && state.flightCooldownMs <= 0) {
      state.feeding = false;
      state.groomTimerMs = 0;
      state.dustMode = '';
      const escAng = state.heading + Math.PI * 0.65;
      launchFlight(state.x + Math.cos(escAng) * 32, state.y + Math.sin(escAng) * 32, 900, 15.0);
      state.behavior = 'escape';
    }
  }
  if (state.bitterBurstMs > 0) state.bitterBurstMs = Math.max(0, state.bitterBurstMs - wallMs);
  if (state.sugarBurstMs > 0) state.sugarBurstMs = Math.max(0, state.sugarBurstMs - wallMs);
  if (state.reflexMode !== 0 && state.reflexTimerMs > 0) {
    state.reflexTimerMs -= wallMs;
    if (state.reflexTimerMs <= 0) { state.reflexMode = 0; state.reflexTimerMs = 0; }
  }
  state.flightCooldownMs = Math.max(0, state.flightCooldownMs - winMs);
  state.bitterCooldownMs = Math.max(0, state.bitterCooldownMs - winMs);

  // Ecology update
  if (state.alive) {
    state.survivalSec += winS;
    if (state.sugarVol <= 0.001) {
      state.respawnTimerMs -= winMs;
      if (state.respawnTimerMs <= 0) spawnSugar();
    }
    if (inBitter) {
      state.health = Math.max(0, state.health - (mn9 > 25 ? 0.16 : 0.015) * winS);
      state.bitterBurstMs = 1500;
      state.bitterOdorId = state.swapped ? 1 : 2;
      if (state.bitterCooldownMs <= 0 && !state.flying && state.behavior !== 'retreat') {
        state.behavior = 'retreat'; state.retreatTimerMs = 550; state.bitterCooldownMs = 2600;
      }
    } else if (state.energy > 0.25) {
      state.health = Math.min(1.0, state.health + 0.008 * winS);
    }

    if (state.flying) {
      state.feeding = false; state.behavior = 'flight'; state.flightMs += winMs;
      const u = Math.max(0, Math.min(1, state.flightMs / Math.max(100, state.flightDurMs)));
      state.z = state.flightPeakMm * Math.sin(Math.PI * u);
      state.x += state.flightVx * winS; state.y += state.flightVy * winS;
      state.speed = Math.hypot(state.flightVx, state.flightVy);
      state.energy = Math.max(0, state.energy - 0.032 * winS);
      if (u >= 1) { state.flying = false; state.z = 0; state.flightMs = 0; state.behavior = 'pause'; state.boutTimerMs = 650; }
    } else if (state.behavior === 'retreat') {
      state.feeding = false; state.retreatTimerMs -= wallMs; state.speed = -9.5;
      state.x -= Math.cos(state.heading) * 9.5 * winS; state.y -= Math.sin(state.heading) * 9.5 * winS;
      if (state.retreatTimerMs <= 0) {
        const ax = state.x - punX, ay = state.y - punY, ad = Math.max(1, Math.hypot(ax, ay));
        state.gfBurstMs = 260;
        launchFlight(state.x + (ax / ad) * 34, state.y + (ay / ad) * 34, 1050, 16.0);
        state.behavior = 'flight';
      }
    } else if (state.behavior === 'groom_head' || state.behavior === 'groom_wings' || state.behavior === 'groom_ant') {
      state.feeding = false; state.speed = 0; state.groomTimerMs -= wallMs;
      if (state.groomTimerMs <= 0) { state.dustMode = ''; state.behavior = 'walk'; state.boutTimerMs = 1100 + brain.rng.uniform01() * 800; }
    } else if (inSugar) {
      state.feeding = true; state.behavior = 'feed'; state.speed = 0;
      state.sugarVol = Math.max(0, state.sugarVol - 0.56 * winS);
      state.energy = Math.min(1.0, state.energy + 0.24 * winS);
      state.sugarOdorId = state.swapped ? 2 : 1;
      if (state.sugarVol <= 0.001) {
        state.mealsEaten++; state.energy = Math.min(1.0, state.energy + 0.22);
        state.feeding = false; state.respawnTimerMs = 900; state.sugarBurstMs = 900;
        state.behavior = brain.rng.uniform01() < 0.55 ? 'groom_head' : 'groom_wings';
        state.groomTimerMs = 2300;
      }
    } else {
      state.feeding = false;
      if (state.energy < 0.45 && odorPeak < 0.22 && state.flightCooldownMs <= 0) {
        const wr = Math.hypot(state.x, state.y);
        const baseAng = wr > 42 ? Math.atan2(-state.y, -state.x) : state.heading;
        const hopAng = baseAng + brain.rng.uniformSym() * 0.45;
        state.gfBurstMs = 260;
        launchFlight(state.x + Math.cos(hopAng) * 26, state.y + Math.sin(hopAng) * 26, 1200, 14.5);
        state.behavior = 'flight';
      } else {
        state.boutTimerMs -= wallMs;
        if (state.boutTimerMs <= 0) {
          if (state.behavior === 'walk') {
            const rp = brain.rng.uniform01();
            if (rp < 0.28) { state.behavior = 'groom_head'; state.groomTimerMs = 2000; }
            else if (rp < 0.44) { state.behavior = 'groom_wings'; state.groomTimerMs = 1900; }
            else { state.behavior = 'pause'; state.boutTimerMs = 450 + brain.rng.uniform01() * 550; }
          } else {
            state.behavior = 'walk'; state.boutTimerMs = 900 + brain.rng.uniform01() * 1100;
          }
        }
        if (state.behavior === 'pause') {
          state.speed = 0; state.energy = Math.max(0, state.energy - 0.006 * winS);
        } else {
          state.behavior = 'walk';
          const fwdSpeed = Math.max(9.5, Math.min(20.0, 11.0 + spHz * 0.28));
          state.heading += turnRate * winS;
          state.speed = fwdSpeed;
          state.x += Math.cos(state.heading) * fwdSpeed * winS;
          state.y += Math.sin(state.heading) * fwdSpeed * winS;
          state.energy = Math.max(0, state.energy - 0.015 * winS);
        }
      }
    }

    const rad = Math.hypot(state.x, state.y);
    if (rad > 60) {
      const nx = state.x / rad, ny = state.y / rad;
      state.x = nx * 59; state.y = ny * 59;
      state.heading = Math.atan2(-ny, -nx) + brain.rng.uniformSym() * 0.45;
      if (state.flying) { state.flightVx *= -0.5; state.flightVy *= -0.5; }
    }
    if (state.health <= 0.0001) { state.alive = false; state.deathCause = 'poison'; state.behavior = 'dead'; state.flying = false; state.feeding = false; state.z = 0; state.speed = 0; }
    else if (state.energy <= 0.0001) { state.alive = false; state.deathCause = 'starvation'; state.behavior = 'dead'; state.flying = false; state.feeding = false; state.z = 0; state.speed = 0; }
  } else {
    state.behavior = 'dead'; state.speed = 0; state.z = 0;
  }

  state.simMs += winMs;
  state.proboscis = state.alive ? Math.max(0, Math.min(1, mn9 / 70.0)) : 0;

  if (state.simMs > 0 && (nowWall - lastAutoSaveWallMs) >= 5000) {
    lastAutoSaveWallMs = nowWall;
    fireAutoSave();
  }

  // Map sub-connectome indices back to exact full FlyWire v783 3D indices!
  const s2f = conn.subToFull;
  const spikes = new Array(brain.spikeAccum.length);
  for (let i = 0; i < brain.spikeAccum.length; i++) spikes[i] = s2f[brain.spikeAccum[i]];
  const rewired = new Array(brain.rewiredAccum.length);
  for (let i = 0; i < brain.rewiredAccum.length; i++) {
    const rw = brain.rewiredAccum[i];
    rewired[i] = [s2f[rw[0]], s2f[rw[1]], rw[2]];
  }

  self.postMessage({
    type: 'tick',
    x: state.x, y: state.y, z: state.z, heading: state.heading, speed: state.speed,
    proboscis: state.proboscis,
    lh1: [state.lh1X, state.lh1Y], lh2: [state.lh2X, state.lh2Y],
    swapped: state.swapped, wash: state.washActive, wash_ms: state.washRemainingMs,
    reflex: state.reflexMode,
    sugar_vol: state.sugarVol, meals: state.mealsEaten,
    feeding: state.feeding, flying: state.flying,
    behavior: state.behavior, groom_hz: grHz, mdn_hz: mdHz,
    dnp01_hz: state.emaDnp01, dnp04_hz: state.emaDnp04, adn1_hz: state.emaAdn1, dng11_hz: state.emaDng11,
    shadow_ms: state.shadowMs,
    energy: state.energy, health: state.health,
    alive: state.alive, cause: state.deathCause, surv_s: state.survivalSec,
    dw: dwVal, mem1: mem.mem1, mem2: mem.mem2,
    mn9, dnaL: dl, dnaR: dr, pam: pamHz, ppl1: ppl1Hz, mbonP: mpHz, mbonL: mlHz,
    val: (mlHz - mpHz) / (mlHz + mpHz + 1.0), gate: meanG, drift, kc: kcAct,
    sim_ms: state.simMs, rt: winS / dtWallS, jitter: brain.jitterFrac,
    cx: cxData ? { ...cxData, compassOffsetDeg: state.compassOffsetDeg, goalStrength: state.fc2GoalStrength, lobeMem } : null,
    rewired, spikes,
  });

  loopTimer = setTimeout(stepLoop, 0);
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.cmd === 'init') {
    try {
      const resp = await fetch(m.url);
      let buf;
      if (!resp.ok && m.fallbackUrl) {
        const fb = await fetch(m.fallbackUrl);
        if (!fb.ok) throw new Error(`HTTP ${resp.status} loading ${m.url} (fallback HTTP ${fb.status})`);
        buf = await fb.arrayBuffer();
      } else if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading ${m.url}`);
      } else {
        buf = await resp.arrayBuffer();
      }
      conn = SubConnectome.fromArrayBuffer(buf);
      brain = new EventDrivenSubBrain(conn);
      let restoredInfo = null;
      try {
        const saved = await idbLoadFlyBrain();
        if (saved) restoredInfo = applySnapshotBuffer(saved);
      } catch (err) {
        console.warn('Ignoring invalid saved fly brain:', err);
        restoredInfo = null;
      }
      lastWallMs = performance.now();
      lastAutoSaveWallMs = lastWallMs;
      self.postMessage({
        type: 'ready',
        format: conn.format,
        cxReady: conn.cxReady,
        v4Ready: !!conn.v4Ready,
        v5Ready: !!brain.v5Ready,
        cxPlasticReady: !!conn.cxPlasticReady,
        nCxPlastic: conn.nCxPlasticEdges || 0,
        nNeurons: conn.nNeurons,
        nStatic: conn.nStaticEdges,
        nPlastic: conn.nPlasticEdges,
        restored: !!restoredInfo,
        ...(restoredInfo || {}),
      });
      if (loopTimer) clearTimeout(loopTimer);
      stepLoop();
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err) });
    }
    return;
  }

  if (!brain) return;
  switch (m.cmd) {
    case 'set_gate':
      if (['local', 'global', 'nogate', 'frozen'].includes(m.mode)) {
        brain.gateMode = m.mode;
        fireAutoSave();
      }
      break;
    case 'set_jitter':
      brain.jitterFrac = Math.max(0, Math.min(0.5, Number(m.value) || 0));
      fireAutoSave();
      break;
    case 'swap_rules':
      state.swapped = !state.swapped;
      fireAutoSave();
      break;
    case 'rotate_cue':
      state.compassOffsetDeg = (state.compassOffsetDeg + 180) % 360;
      fireAutoSave();
      break;
    case 'save_now': {
      if (!state.alive) {
        if (!m.silent) {
          self.postMessage({
            type: 'save_error',
            message: 'Fly is deceased — tap New Fly or Revive first (Export .fly still saves its brain).',
          });
        }
        break;
      }
      const sleepPause = !!m.sleepPause;
      if (sleepPause && !m.silent) {
        startSleepReplayAndSave();
        break;
      }
      try {
        const snap = buildSnapshotBuffer();
        await idbSaveFlyBrain(snap);
        lastAutoSaveWallMs = performance.now();
        if (!m.silent) {
          const mem = brain.computeOdorMemory();
          self.postMessage({
            type: 'saved',
            savedAt: Date.now(),
            drift: brain.computeRelDrift(),
            meals: state.mealsEaten,
            mem1: mem.mem1,
            mem2: mem.mem2,
            sleepPause: false,
          });
        }
      } catch (err) {
        if (!m.silent) {
          self.postMessage({ type: 'save_error', message: String(err) });
        }
      }
      break;
    }
    case 'export_brain': {
      try {
        const buffer = buildSnapshotBuffer();
        self.postMessage(
          {
            type: 'export_data',
            buffer,
            drift: brain.computeRelDrift(),
            meals: state.mealsEaten,
            simSec: state.simMs / 1000.0,
          },
          [buffer]
        );
      } catch (err) {
        self.postMessage({ type: 'import_error', message: 'Export failed: ' + String(err) });
      }
      break;
    }
    case 'import_brain': {
      try {
        const info = applySnapshotBuffer(m.buffer);
        state.paused = false;
        if (state.alive) {
          const persistBuf = buildSnapshotBuffer();
          await idbSaveFlyBrain(persistBuf).catch(() => {});
        }
        lastAutoSaveWallMs = performance.now();
        self.postMessage({ type: 'imported', ...info });
      } catch (err) {
        self.postMessage({ type: 'import_error', message: String(err.message || err) });
      }
      break;
    }
    case 'trigger_wash':
      if (state.washActive) { state.washActive = false; state.washRemainingMs = 0; }
      else { state.washActive = true; state.washRemainingMs = 5000; }
      break;
    case 'set_reflex': {
      const nm = Number(m.mode) | 0;
      if (state.reflexMode === nm && nm !== 0) { state.reflexMode = 0; state.reflexTimerMs = 0; }
      else { state.reflexMode = nm; state.reflexTimerMs = nm === 0 ? 0 : 2000; }
      break;
    }
    case 'drop_sugar': {
      let px = Number.isFinite(m.x) ? m.x : state.x + Math.cos(state.heading) * 28;
      let py = Number.isFinite(m.y) ? m.y : state.y + Math.sin(state.heading) * 28;
      const r = Math.hypot(px, py);
      if (r > 52) { px *= 52 / r; py *= 52 / r; }
      if (state.swapped) { state.lh2X = px; state.lh2Y = py; }
      else { state.lh1X = px; state.lh1Y = py; }
      state.sugarVol = 1.0; state.respawnTimerMs = 0;
      break;
    }
    case 'trigger_groom':
      if (state.alive && !state.flying) {
        state.behavior = state.behavior === 'groom_head' ? 'groom_wings' : 'groom_head';
        state.dustMode = '';
        state.groomTimerMs = 3200;
      }
      break;
    case 'trigger_eye_dust':
      if (state.alive && !state.flying) {
        state.behavior = 'groom_head';
        state.dustMode = 'eye';
        state.groomTimerMs = 3000;
      }
      break;
    case 'trigger_ant_dust':
      if (state.alive && !state.flying) {
        state.behavior = 'groom_ant';
        state.dustMode = 'ant';
        state.groomTimerMs = 3000;
      }
      break;
    case 'looming_shadow':
      if (state.alive) {
        state.shadowMs = 650;
        state.shadowTotalMs = 650;
        state.flightCooldownMs = 0;
      }
      break;
    case 'buzz_flight':
      if (state.alive && !state.flying) {
        const ang = brain.rng.uniform01() * 2 * Math.PI;
        const rad = 12 + brain.rng.uniform01() * 32;
        launchFlight(Math.cos(ang) * rad, Math.sin(ang) * rad, 1150, 16.5);
      }
      break;
    case 'move_plume':
      if (Number(m.which) === 1) { state.lh1X = Number(m.x); state.lh1Y = Number(m.y); }
      else { state.lh2X = Number(m.x); state.lh2Y = Number(m.y); }
      break;
    case 'toggle_pause':
      if (sleepReplayActive) {
        sleepReplayCancel = true;
      } else {
        state.paused = !state.paused;
      }
      break;
    case 'wipe_gamma': {
      sleepReplayCancel = true;
      const w = brain.wipeGammaMemory();
      fireAutoSave();
      self.postMessage({
        type: 'gamma_wiped',
        wipedEdges: w.wipedEdges,
        lobeMem: w.lobeMem,
        mem1: w.mem.mem1,
        mem2: w.mem.mem2,
        drift: brain.computeRelDrift(),
      });
      break;
    }
    case 'reset':
    case 'revive':
      sleepReplayCancel = true;
      resetAll();
      lastAutoSaveWallMs = performance.now();
      await idbClearFlyBrain().catch(() => {});
      break;
    case 'revive_keep_brain':
      sleepReplayCancel = true;
      reviveKeepBrain();
      lastAutoSaveWallMs = performance.now();
      fireAutoSave();
      break;
  }
};
