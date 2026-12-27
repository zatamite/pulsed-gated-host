// brainEngine.js — Exact TypedArray port of fly_brain_engine.cpp (Event-Driven LIF + keyed_local_mbon_pe)
// Runs real FlyWire v783 sub-connectome (magic: FLYSUB01) with ALL 62,261 plastic KC->MBON synapses.
// Zero backpropagation, zero fake gate constants, zero external dependencies.

const GROUP_NAMES = [
  'kc', 'mbon_pam', 'mbon_ppl1', 'pam_dan', 'ppl1_dan',
  'sugar_grn', 'bitter_grn',
  'lh1_l', 'lh1_r', 'lh2_l', 'lh2_r', 'blended_dist',
  'dna02', 'mn9_l', 'speed_dn',
  'jo_ce', 'groom_dn', 'mdn', 'gf', 'p9',
];

function binarySearchSorted(arr, target) {
  let lo = 0, hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = arr[mid];
    if (v === target) return true;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return false;
}

// Fast deterministic PRNG (Mulberry32 — clean 32-bit math in JS, no BigInt overhead)
export class Rng {
  constructor(seed = 42) { this.s = seed >>> 0; }
  nextU32() {
    let t = (this.s += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0);
  }
  uniform01() { return this.nextU32() / 4294967296; }
  uniformSym() { return this.uniform01() * 2.0 - 1.0; }
}

// Deterministic hash-based jitter factor per edge (matching Suite 2B & C++ edge_jitter)
function edgeJitter(edgeId, jitterFrac) {
  if (jitterFrac <= 0) return 1.0;
  let h = (edgeId + 0x9E3779B9) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85EBCA6B) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  const u = (h / 4294967296) * 2.0 - 1.0;
  const f = 1.0 + u * jitterFrac;
  return f > 0 ? f : 0;
}

export class SubConnectome {
  static fromArrayBuffer(buf) {
    const c = new SubConnectome();
    const u8 = new Uint8Array(buf);
    const magic = String.fromCharCode(...u8.subarray(0, 8));
    if (magic !== 'FLYSUB01') {
      throw new Error(`Invalid sub-connectome magic: ${magic}`);
    }
    const dv = new DataView(buf);
    let pos = 8;
    const readU32 = () => { const v = dv.getUint32(pos, true); pos += 4; return v; };
    const readF32 = () => { const v = dv.getFloat32(pos, true); pos += 4; return v; };
    const readArr = (Ctor, count) => {
      const bytes = count * Ctor.BYTES_PER_ELEMENT;
      // Copy slice if alignment doesn't match TypedArray requirement
      const out = (pos % Ctor.BYTES_PER_ELEMENT === 0)
        ? new Ctor(buf, pos, count)
        : new Ctor(buf.slice(pos, pos + bytes));
      pos += bytes;
      return out;
    };

    c.nNeurons = readU32();
    c.nStaticEdges = readU32();
    c.nPlasticEdges = readU32();
    c.wSyn = readF32();
    c.fPoi = readF32();
    c.aplL = readU32();
    c.aplR = readU32();

    c.subToFull = readArr(Int32Array, c.nNeurons);
    c.preIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.stPost = readArr(Uint16Array, c.nStaticEdges);
    c.stCnt = readArr(Int16Array, c.nStaticEdges);

    c.plPreIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.plPre = readArr(Uint16Array, c.nPlasticEdges);
    c.plPost = readArr(Uint16Array, c.nPlasticEdges);
    c.plWInit = readArr(Float32Array, c.nPlasticEdges);
    c.plLock = readArr(Uint8Array, c.nPlasticEdges);

    c.aplInIdx = []; c.aplInW = [];
    c.aplOutIdx = []; c.aplOutW = [];
    for (let s = 0; s < 2; s++) {
      const nin = readU32();
      const nout = readU32();
      c.aplInIdx.push(readArr(Uint16Array, nin));
      c.aplInW.push(readArr(Float32Array, nin));
      c.aplOutIdx.push(readArr(Uint16Array, nout));
      c.aplOutW.push(readArr(Float32Array, nout));
    }

    c.groups = {};
    for (const nm of GROUP_NAMES) {
      const cnt = readU32();
      c.groups[nm] = readArr(Uint16Array, cnt);
    }
    return c;
  }
}

export class EventDrivenSubBrain {
  constructor(conn) {
    this.c = conn;
    // Exact LIF & plasticity constants matching fly_brain_engine.cpp & EGHH v1.0
    this.dt = 0.1;
    this.vRest = -52.0;
    this.vReset = -52.0;
    this.vThresh = -45.0;
    this.tauM = 20.0;
    this.tauSyn = 5.0;
    this.refStepsDefault = 22;
    this.delaySteps = 18;
    this.aplGain = 0.002;
    this.tauApl = 5.0;

    this.eta = 0.045;
    this.tauE = 80.0;
    this.tauDan = 100.0;
    this.tauDanSlow = 600.0;
    this.danNormHz = 150.0;
    this.betaRec = 0.6;
    this.boundMult = 2.5;
    this.alphaNorm = 0.5;
    this.tauFast = 150.0;
    this.tauPred = 600.0;
    this.rEps = 2.0;
    this.peThresh = 0.55;
    this.kPe = 10.0;
    this.danBurstThresh = 0.10;
    this.localMbonRHalf = 6.0;

    const dt = this.dt;
    this.aM = Math.exp(-dt / this.tauM);
    this.aS = Math.exp(-dt / this.tauSyn);
    this.cGs = (this.tauSyn / (this.tauM - this.tauSyn)) * (this.aM - this.aS);
    this.poiWeight = conn.wSyn * conn.fPoi;
    this.aplDecay = Math.exp(-dt / this.tauApl);
    this.aplScale = this.aplGain * dt;
    this.decayE = Math.exp(-dt / this.tauE);
    this.decayDan = Math.exp(-dt / this.tauDan);
    this.alphaDan = 1000.0 / this.tauDan;
    this.decayDanSlow = Math.exp(-dt / this.tauDanSlow);
    this.decayFast = Math.exp(-dt / this.tauFast);
    this.alphaFast = 1000.0 / this.tauFast;
    this.decayPred = Math.exp(-dt / this.tauPred);
    this.alphaPred = 1000.0 / this.tauPred;

    const N = conn.nNeurons;
    const Epl = conn.nPlasticEdges;
    const G = conn.groups;

    this.v = new Float32Array(N).fill(this.vRest);
    this.g = new Float32Array(N);
    this.refCnt = new Int16Array(N);
    this.isActivePoi = new Uint8Array(N);
    this.isKeyedMbon = new Uint8Array(N);
    this.isKc = new Uint8Array(N);
    this.nodeInActive = new Uint8Array(N);
    this.activeNodes = new Int32Array(N);
    this.activeLen = 0;

    this.delayBuf = Array.from({ length: this.delaySteps }, () => []);
    this.delayPtr = 0;
    this.stepIdx = 0;

    for (let i = 0; i < G.kc.length; i++) this.isKc[G.kc[i]] = 1;

    this.aplInWNode = [new Float32Array(N), new Float32Array(N)];
    for (let s = 0; s < 2; s++) {
      const idx = conn.aplInIdx[s], w = conn.aplInW[s];
      for (let k = 0; k < idx.length; k++) this.aplInWNode[s][idx[k]] += w[k];
    }
    this.aplState = new Float32Array(2);

    const mbonList = [];
    for (let i = 0; i < G.mbon_pam.length; i++) {
      const id = G.mbon_pam[i];
      this.isKeyedMbon[id] = 1;
      mbonList.push(id);
    }
    for (let i = 0; i < G.mbon_ppl1.length; i++) {
      const id = G.mbon_ppl1[i];
      this.isKeyedMbon[id] = 2;
      mbonList.push(id);
    }
    mbonList.sort((a, b) => a - b);
    this.mbonAllIdx = new Uint16Array(mbonList);

    this.eKc = new Float32Array(N);
    this.rFastMbon = new Float32Array(N);
    this.rPredMbon = new Float32Array(N);
    this.sExc0 = new Float32Array(N);
    this.sInh0 = new Float32Array(N);

    // Per-MBON incoming plastic edge lists (for fast O(active) plasticity updates)
    const tmpIn = Array.from({ length: N }, () => []);
    this.wPlastic = new Float32Array(conn.plWInit);
    this.wMax = new Float32Array(Epl);
    this.wSign = new Float32Array(Epl);
    let normSq = 0.0;
    for (let e = 0; e < Epl; e++) {
      const wi = conn.plWInit[e];
      const wa = Math.abs(wi);
      this.wSign[e] = wi >= 0 ? 1.0 : -1.0;
      this.wMax[e] = this.boundMult * Math.max(wa, conn.wSyn);
      normSq += wi * wi;
      const post = conn.plPost[e];
      if (wi >= 0) this.sExc0[post] += wa;
      else this.sInh0[post] += wa;
      tmpIn[post].push(e);
    }
    this.mbonInEdges = new Array(N);
    for (let i = 0; i < mbonList.length; i++) {
      const m = mbonList[i];
      this.mbonInEdges[m] = new Int32Array(tmpIn[m]);
    }
    this.wInitNorm = Math.max(1e-6, Math.sqrt(normSq));

    // Tag KCs selectively driven by direct 1-hop LH1 vs LH2 ALPNs (for readout & closed-loop MBON->steering!)
    const in1 = new Int32Array(N);
    const in2 = new Int32Array(N);
    const addCounts = (src, out) => {
      for (let i = 0; i < src.length; i++) {
        const pre = src[i];
        const s0 = conn.preIndptr[pre], s1 = conn.preIndptr[pre + 1];
        for (let e = s0; e < s1; e++) {
          const cnt = conn.stCnt[e];
          if (cnt > 0) out[conn.stPost[e]] += cnt;
        }
      }
    };
    addCounts(G.lh1_l, in1); addCounts(G.lh1_r, in1);
    addCounts(G.lh2_l, in2); addCounts(G.lh2_r, in2);

    this.kcOdorTag = new Uint8Array(N); // 0=shared/other, 1=LH1-selective, 2=LH2-selective
    let n1 = 0, n2 = 0;
    for (let i = 0; i < G.kc.length; i++) {
      const k = G.kc[i];
      const a = in1[k], b = in2[k];
      if (a >= 3 && a > 2 * b) { this.kcOdorTag[k] = 1; n1++; }
      else if (b >= 3 && b > 2 * a) { this.kcOdorTag[k] = 2; n2++; }
      else if (a > b && a >= 2) { this.kcOdorTag[k] = 1; n1++; }
      else if (b > a && b >= 2) { this.kcOdorTag[k] = 2; n2++; }
    }
    this.nKcTag1 = n1;
    this.nKcTag2 = n2;

    // Precompute baseline init weight sums per (odorTag, compartment) for exact fractional memory readout
    this.memBase = { p1: 0, l1: 0, p2: 0, l2: 0 };
    for (let i = 0; i < mbonList.length; i++) {
      const m = mbonList[i];
      const isP = this.isKeyedMbon[m] === 1;
      const edges = this.mbonInEdges[m];
      for (let j = 0; j < edges.length; j++) {
        const e = edges[j];
        const tag = this.kcOdorTag[conn.plPre[e]];
        const wa = Math.abs(conn.plWInit[e]);
        if (tag === 1) { if (isP) this.memBase.p1 += wa; else this.memBase.l1 += wa; }
        else if (tag === 2) { if (isP) this.memBase.p2 += wa; else this.memBase.l2 += wa; }
      }
    }

    // Also precompute speed DN lookup set for fast checks
    this.isSpeedDn = new Uint8Array(N);
    for (let i = 0; i < G.speed_dn.length; i++) this.isSpeedDn[G.speed_dn[i]] = 1;
    this.isGroomDn = new Uint8Array(N);
    for (let i = 0; i < G.groom_dn.length; i++) this.isGroomDn[G.groom_dn[i]] = 1;
    this.isMdn = new Uint8Array(N);
    for (let i = 0; i < G.mdn.length; i++) this.isMdn[G.mdn[i]] = 1;

    this.mn9Id = G.mn9_l.length ? G.mn9_l[0] : -1;
    this.dna02LId = G.dna02.length >= 2 ? G.dna02[0] : -1;
    this.dna02RId = G.dna02.length >= 2 ? G.dna02[1] : -1;

    this.rPamDan = 0; this.rPpl1Dan = 0;
    this.dPamSlow = 0; this.dPpl1Slow = 0;
    this.jitterFrac = 0;
    this.gateMode = 'local'; // 'local' | 'global' | 'nogate' | 'frozen'

    this.kcFiredWin = new Uint8Array(N);
    this.spikeAccum = [];
    this.rewiredAccum = [];
    this.dwAccum = 0;
    this.rng = new Rng(42);
    this.resetWindowCounters();
  }

  markActive(i) {
    if (!this.nodeInActive[i]) {
      this.nodeInActive[i] = 1;
      this.activeNodes[this.activeLen++] = i;
    }
  }

  resetWindowCounters() {
    this.cntMn9 = 0; this.cntDna02L = 0; this.cntDna02R = 0;
    this.cntPamDan = 0; this.cntPpl1Dan = 0;
    this.cntMbonPam = 0; this.cntMbonPpl1 = 0;
    this.cntSpeedDn = 0; this.cntGroomDn = 0; this.cntMdn = 0;
    this.sumGateMbon = 0; this.cntGateSamples = 0;
    const kcs = this.c.groups.kc;
    for (let i = 0; i < kcs.length; i++) this.kcFiredWin[kcs[i]] = 0;
    this.spikeAccum.length = 0;
    this.rewiredAccum.length = 0;
    this.dwAccum = 0;
  }

  resetActivityOnly() {
    this.v.fill(this.vRest);
    this.g.fill(0);
    this.refCnt.fill(0);
    this.nodeInActive.fill(0);
    this.activeLen = 0;
    for (let i = 0; i < this.delaySteps; i++) this.delayBuf[i].length = 0;
    this.delayPtr = 0;
    this.aplState[0] = 0; this.aplState[1] = 0;
    this.resetWindowCounters();
  }

  resetAll() {
    this.resetActivityOnly();
    this.stepIdx = 0;
    this.wPlastic.set(this.c.plWInit);
    this.eKc.fill(0);
    this.rFastMbon.fill(0);
    this.rPredMbon.fill(0);
    this.rPamDan = 0; this.rPpl1Dan = 0;
    this.dPamSlow = 0; this.dPpl1Slow = 0;
  }

  computeRelDrift() {
    let sq = 0;
    const wp = this.wPlastic, wi = this.c.plWInit;
    for (let e = 0; e < wp.length; e++) {
      const d = wp[e] - wi[e];
      sq += d * d;
    }
    return Math.sqrt(sq) / this.wInitNorm;
  }

  // Live learned odor valence directly from the 62,261 real KC->MBON weights!
  // Positive = learned approach (PAM-dominant LTD -> PPL1 MBON dominates), Negative = learned avoidance
  computeOdorMemory() {
    let p1 = 0, l1 = 0, p2 = 0, l2 = 0;
    const wp = this.wPlastic;
    const pre = this.c.plPre;
    const tag = this.kcOdorTag;
    const mbon = this.mbonAllIdx;
    for (let i = 0; i < mbon.length; i++) {
      const m = mbon[i];
      const isP = this.isKeyedMbon[m] === 1;
      const edges = this.mbonInEdges[m];
      for (let j = 0; j < edges.length; j++) {
        const e = edges[j];
        const t = tag[pre[e]];
        if (t === 0) continue;
        const wa = Math.abs(wp[e]);
        if (t === 1) { if (isP) p1 += wa; else l1 += wa; }
        else { if (isP) p2 += wa; else l2 += wa; }
      }
    }
    const b = this.memBase;
    const rP1 = b.p1 > 1e-6 ? p1 / b.p1 : 1;
    const rL1 = b.l1 > 1e-6 ? l1 / b.l1 : 1;
    const rP2 = b.p2 > 1e-6 ? p2 / b.p2 : 1;
    const rL2 = b.l2 > 1e-6 ? l2 / b.l2 : 1;
    // Note: in Drosophila MB, PAM LTD weakens PAM-MBON (approach disinhibition -> positive),
    // while PPL1 LTD weakens PPL1-MBON (avoidance disinhibition -> negative).
    const clamp = (x) => (x < -1 ? -1 : x > 1 ? 1 : x);
    return {
      mem1: clamp((rL1 - rP1) * 4.5),
      mem2: clamp((rL2 - rP2) * 4.5),
      raw1: rL1 - rP1,
      raw2: rL2 - rP2,
    };
  }

  softNormalizeEi() {
    const mbon = this.mbonAllIdx;
    const wp = this.wPlastic, wSign = this.wSign, wMax = this.wMax;
    const sE0 = this.sExc0, sI0 = this.sInh0;
    const alpha = this.alphaNorm;
    for (let i = 0; i < mbon.length; i++) {
      const m = mbon[i];
      const edges = this.mbonInEdges[m];
      let se = 0, si = 0;
      for (let j = 0; j < edges.length; j++) {
        const e = edges[j];
        const wa = Math.abs(wp[e]);
        if (wSign[e] > 0) se += wa; else si += wa;
      }
      let re = 1, ri = 1;
      if (sE0[m] > 1e-6 && se > 1e-6) {
        let q = sE0[m] / se;
        if (q < 0.5) q = 0.5; else if (q > 2.0) q = 2.0;
        re = 1.0 + alpha * (q - 1.0);
      }
      if (sI0[m] > 1e-6 && si > 1e-6) {
        let q = sI0[m] / si;
        if (q < 0.5) q = 0.5; else if (q > 2.0) q = 2.0;
        ri = 1.0 + alpha * (q - 1.0);
      }
      for (let j = 0; j < edges.length; j++) {
        const e = edges[j];
        const wa = Math.abs(wp[e]);
        const scl = wSign[e] > 0 ? re : ri;
        const nv = wa * scl;
        wp[e] = (nv > wMax[e] ? wMax[e] : nv) * wSign[e];
      }
    }
  }

  step(poiIdx, poiRate, poiLen, doPlasticity, collectVisual) {
    const c = this.c;
    const ws = c.wSyn;
    const jfrac = this.jitterFrac;
    const preIndptr = c.preIndptr, stPost = c.stPost, stCnt = c.stCnt;
    const plPreIndptr = c.plPreIndptr, plPost = c.plPost, wp = this.wPlastic;
    const g = this.g, v = this.v, ref = this.refCnt;

    // 1. Pop delayed spikes and propagate ONLY outgoing edges of neurons that fired
    const del = this.delayBuf[this.delayPtr];
    for (let di = 0; di < del.length; di++) {
      const pre = del[di];
      const s0 = preIndptr[pre], s1 = preIndptr[pre + 1];
      if (jfrac <= 0) {
        for (let e = s0; e < s1; e++) {
          const post = stPost[e];
          g[post] += stCnt[e] * ws;
          if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
        }
      } else {
        for (let e = s0; e < s1; e++) {
          const post = stPost[e];
          g[post] += stCnt[e] * ws * edgeJitter(e, jfrac);
          if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
        }
      }
      const p0 = plPreIndptr[pre], p1 = plPreIndptr[pre + 1];
      for (let e = p0; e < p1; e++) {
        const post = plPost[e];
        g[post] += wp[e];
        if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
      }
    }
    del.length = 0;

    // 2. Inject hemispheric graded GABAergic APL_L/R into KCs
    for (let s = 0; s < 2; s++) {
      const st = this.aplState[s];
      if (st > 1e-6) {
        const oidx = c.aplOutIdx[s], ow = c.aplOutW[s];
        for (let k = 0; k < oidx.length; k++) {
          const post = oidx[k];
          g[post] += ow[k] * st;
          if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
        }
      }
    }

    // 3. Apply external Poisson sensory drive directly to v (zero ref_steps on active inputs)
    const dtSec = this.dt / 1000.0;
    const isPoi = this.isActivePoi;
    for (let i = 0; i < poiLen; i++) {
      const idx = poiIdx[i];
      const rate = poiRate[i];
      if (rate > 0) {
        isPoi[idx] = 1;
        const prob = rate * dtSec;
        if (this.rng.uniform01() < (prob > 1 ? 1 : prob)) {
          v[idx] += this.poiWeight;
          if (!this.nodeInActive[idx]) { this.nodeInActive[idx] = 1; this.activeNodes[this.activeLen++] = idx; }
        }
      }
    }

    // 4. Integrate ONLY active nodes (event-driven LIF update)
    const aM = this.aM, aS = this.aS, cGs = this.cGs;
    const vRest = this.vRest, vReset = this.vReset, vThresh = this.vThresh;
    const active = this.activeNodes;
    const nInA = this.nodeInActive;
    const isKc = this.isKc, isKeyed = this.isKeyedMbon;
    const eKc = this.eKc, rFast = this.rFastMbon, rPred = this.rPredMbon;
    const kcFW = this.kcFiredWin;
    let writeI = 0;
    const curLen = this.activeLen;
    for (let i = 0; i < curLen; i++) {
      const id = active[i];
      if (ref[id] > 0) {
        ref[id] -= 1;
        active[writeI++] = id;
        continue;
      }
      const vi = vRest + (v[id] - vRest) * aM + g[id] * cGs;
      const gi = g[id] * aS;
      if (vi > vThresh) {
        v[id] = vReset;
        g[id] = 0;
        ref[id] = isPoi[id] ? 0 : this.refStepsDefault;
        del.push(id);
        active[writeI++] = id;

        if (collectVisual && this.spikeAccum.length < 900) this.spikeAccum.push(id);
        if (isKc[id]) { eKc[id] += 1.0; kcFW[id] = 1; }
        const km = isKeyed[id];
        if (km === 1) { this.cntMbonPam++; rFast[id] += this.alphaFast; rPred[id] += this.alphaPred; }
        else if (km === 2) { this.cntMbonPpl1++; rFast[id] += this.alphaFast; rPred[id] += this.alphaPred; }
        if (id === this.mn9Id) this.cntMn9++;
        if (id === this.dna02LId) this.cntDna02L++;
        else if (id === this.dna02RId) this.cntDna02R++;
        if (this.isSpeedDn[id]) this.cntSpeedDn++;
        if (this.isGroomDn[id]) this.cntGroomDn++;
        if (this.isMdn[id]) this.cntMdn++;
      } else {
        v[id] = vi;
        g[id] = gi;
        if (Math.abs(vi - vRest) > 1e-4 || Math.abs(gi) > 1e-4) {
          active[writeI++] = id;
        } else {
          v[id] = vRest;
          g[id] = 0;
          nInA[id] = 0;
        }
      }
    }
    this.activeLen = writeI;
    for (let i = 0; i < poiLen; i++) isPoi[poiIdx[i]] = 0;

    // 5. APL graded update & DAN spike counts strictly from emitted spikes
    this.aplState[0] *= this.aplDecay;
    this.aplState[1] *= this.aplDecay;
    let driveL = 0, driveR = 0;
    let nPamSpk = 0, nPpl1Spk = 0;
    const aplWL = this.aplInWNode[0], aplWR = this.aplInWNode[1];
    const pamArr = c.groups.pam_dan, ppl1Arr = c.groups.ppl1_dan;
    for (let i = 0; i < del.length; i++) {
      const id = del[i];
      driveL += aplWL[id];
      driveR += aplWR[id];
      if (binarySearchSorted(pamArr, id)) { nPamSpk++; this.cntPamDan++; }
      if (binarySearchSorted(ppl1Arr, id)) { nPpl1Spk++; this.cntPpl1Dan++; }
    }
    this.aplState[0] += driveL * this.aplScale;
    this.aplState[1] += driveR * this.aplScale;

    // 6. Decay KC eligibility & MBON / DAN EMA traces
    const kcs = c.groups.kc;
    const decE = this.decayE;
    for (let i = 0; i < kcs.length; i++) eKc[kcs[i]] *= decE;
    const mbon = this.mbonAllIdx;
    const decF = this.decayFast, decP = this.decayPred;
    for (let i = 0; i < mbon.length; i++) {
      const m = mbon[i];
      rFast[m] *= decF;
      rPred[m] *= decP;
    }
    const pamNow = pamArr.length ? nPamSpk / pamArr.length : 0;
    const ppl1Now = ppl1Arr.length ? nPpl1Spk / ppl1Arr.length : 0;
    this.rPamDan = this.rPamDan * this.decayDan + pamNow * this.alphaDan;
    this.rPpl1Dan = this.rPpl1Dan * this.decayDan + ppl1Now * this.alphaDan;
    let dPam = this.rPamDan / this.danNormHz;
    let dPpl1 = this.rPpl1Dan / this.danNormHz;
    if (dPam > 1) dPam = 1; else if (dPam < 0) dPam = 0;
    if (dPpl1 > 1) dPpl1 = 1; else if (dPpl1 < 0) dPpl1 = 0;
    const decDS = this.decayDanSlow;
    this.dPamSlow = this.dPamSlow * decDS + dPam * (1.0 - decDS);
    this.dPpl1Slow = this.dPpl1Slow * decDS + dPpl1 * (1.0 - decDS);

    // 7. Zero-backprop keyed KC->MBON plasticity (exact EGHH v1.0 equations!)
    if (doPlasticity && this.gateMode !== 'frozen' && (dPam + dPpl1) > 1e-6) {
      let gValLane = 0;
      if (this.gateMode === 'global') {
        let rp = 0, rl = 0;
        const mp = c.groups.mbon_pam, ml = c.groups.mbon_ppl1;
        for (let i = 0; i < mp.length; i++) rp += rFast[mp[i]];
        for (let i = 0; i < ml.length; i++) rl += rFast[ml[i]];
        rp /= Math.max(1, mp.length);
        rl /= Math.max(1, ml.length);
        const vLive = (rl - rp) / (rl + rp + 1.0);
        const tSign = dPam >= dPpl1 ? 1.0 : -1.0;
        const surp = Math.abs(tSign - Math.tanh(2.0 * vLive));
        gValLane = (dPam + dPpl1) > 0.05 ? 1.0 / (1.0 + Math.exp(-this.kPe * (surp - this.peThresh))) : 0;
      }
      const dpBurst = Math.max(0, dPam - 0.8 * this.dPamSlow);
      const dlBurst = Math.max(0, dPpl1 - 0.8 * this.dPpl1Slow);
      const pamB = dpBurst > this.danBurstThresh;
      const ppl1B = dlBurst > this.danBurstThresh;
      const pamDomB = dpBurst >= dlBurst;

      let gSum = 0;
      const plPre = c.plPre, wMax = this.wMax, wSign = this.wSign;
      const etaDt = this.eta * this.dt;
      const betaRec = this.betaRec;
      for (let i = 0; i < mbon.length; i++) {
        const m = mbon[i];
        const isP = isKeyed[m] === 1;
        let gm = 1.0;
        if (this.gateMode !== 'nogate') {
          const rf = rFast[m], rp = rPred[m];
          const surpLoc = Math.abs(rf - rp) / (rp + this.rEps);
          const gLoc = 1.0 / (1.0 + Math.exp(-this.kPe * (surpLoc - this.peThresh)));
          gm = gLoc;
          if (this.gateMode === 'global') {
            if (gValLane > gm) gm = gValLane;
          } else if (this.gateMode === 'local' && (pamB || ppl1B)) {
            const a = rf / (rf + this.localMbonRHalf);
            const mis = isP ? (pamDomB ? 2.0 * a : 2.0 * (1.0 - a))
                            : (pamDomB ? 2.0 * (1.0 - a) : 2.0 * a);
            const gMis = 1.0 / (1.0 + Math.exp(-this.kPe * (mis - this.peThresh)));
            if (gMis > gm) gm = gMis;
          }
        }
        gSum += gm;
        const stepScl = etaDt * gm;
        const ltdD = isP ? dPam : dPpl1;
        const recD = isP ? dPpl1 : dPam;
        const edges = this.mbonInEdges[m];
        for (let j = 0; j < edges.length; j++) {
          const e = edges[j];
          const ek = eKc[plPre[e]];
          if (ek < 1e-4) continue;
          const oldW = wp[e];
          const wa = Math.abs(oldW);
          let wr = wa / wMax[e];
          if (wr > 1) wr = 1; else if (wr < 0) wr = 0;
          const dmag = (-ltdD * wr + betaRec * recD * (1.0 - wr)) * ek;
          const nv = wa + stepScl * dmag;
          const newW = (nv > 0 ? nv : 0) * wSign[e];
          const adw = Math.abs(newW - oldW);
          if (adw > 1e-5) {
            this.dwAccum += adw;
            if (collectVisual && this.rewiredAccum.length < 120 && adw > 4e-5) {
              this.rewiredAccum.push([plPre[e], m, isP ? 1 : 2]);
            }
          }
          wp[e] = newW;
        }
      }
      if (mbon.length) {
        this.sumGateMbon += gSum / mbon.length;
        this.cntGateSamples++;
      }
    }

    // 8. Soft separate E/I normalization every 10 ms (100 steps)
    this.stepIdx++;
    if (doPlasticity && (this.stepIdx % 100) === 0) this.softNormalizeEi();
    this.delayPtr = (this.delayPtr + 1) % this.delaySteps;
  }
}
