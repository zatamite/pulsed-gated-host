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
    if (magic === 'FLYSUB03') {
      return SubConnectome.fromV4ArrayBuffer(buf, u8);
    }
    if (magic === 'FLYSUB02') {
      return SubConnectome.fromV3ArrayBuffer(buf, u8);
    }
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
    c.format = 'FLYSUB01';
    c.plLobe = null;
    c.cxReady = false;
    c.v4Ready = false;
    c.cxPlasticReady = false;
    return c;
  }

  static fromV4ArrayBuffer(buf, u8) {
    const c = new SubConnectome();
    const dv = new DataView(buf);
    let pos = 8;
    const jsonLen = dv.getUint32(pos, true); pos += 4;
    const padLen = (4 - (jsonLen % 4)) % 4;
    const meta = JSON.parse(new TextDecoder().decode(u8.subarray(pos, pos + jsonLen)));
    pos += jsonLen + padLen;

    const readArr = (Ctor, count) => {
      const bytes = count * Ctor.BYTES_PER_ELEMENT;
      const out = (pos % Ctor.BYTES_PER_ELEMENT === 0)
        ? new Ctor(buf, pos, count)
        : new Ctor(buf.slice(pos, pos + bytes));
      pos += bytes;
      return out;
    };
    const readU32 = () => {
      const v = dv.getUint32(pos, true);
      pos += 4;
      return v;
    };

    c.format = 'FLYSUB03';
    c.aplMode = meta.apl_mode || 'full_connectome';
    c.nNeurons = meta.n_neurons;
    c.nStaticEdges = meta.n_static;
    c.nPlasticEdges = meta.n_plastic;
    c.nCxPlasticEdges = meta.n_cx_plastic || 0;
    c.wSyn = meta.w_syn;
    c.fPoi = meta.f_poi;
    c.aplL = meta.apl_l;
    c.aplR = meta.apl_r;
    c.plasticLobeCounts = meta.plastic_lobe_counts || { e_gamma: 0, e_ab: 0, e_other: 0 };

    c.subToFull = readArr(Int32Array, c.nNeurons);
    c.preIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.stPost = readArr(Uint16Array, c.nStaticEdges);
    c.stCnt = readArr(Int16Array, c.nStaticEdges);
    c.stDanRole = readArr(Uint8Array, c.nStaticEdges);

    c.plPreIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.plPre = readArr(Uint16Array, c.nPlasticEdges);
    c.plPost = readArr(Uint16Array, c.nPlasticEdges);
    c.plWInit = readArr(Float32Array, c.nPlasticEdges);
    c.plLock = readArr(Uint8Array, c.nPlasticEdges);
    c.plLobe = readArr(Uint8Array, c.nPlasticEdges);

    c.cxPlPreIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.cxPlPre = readArr(Uint16Array, c.nCxPlasticEdges);
    c.cxPlPost = readArr(Uint16Array, c.nCxPlasticEdges);
    c.cxPlWInit = readArr(Float32Array, c.nCxPlasticEdges);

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
    for (const [k, arr] of Object.entries(meta.groups || {})) {
      c.groups[k] = Uint16Array.from(arr);
    }
    c.cxReady = !!(c.groups.epg_c0 && c.groups.fc2ab_c0 && c.groups.pfl3_l_c0 && c.groups.fb1h);
    c.v4Ready = !!(c.cxReady && c.groups.pam_ab_strict?.length && c.groups.ppl1_ab_strict?.length);
    c.cxPlasticReady = c.nCxPlasticEdges > 0;
    return c;
  }

  static fromV3ArrayBuffer(buf, u8) {
    const c = new SubConnectome();
    const dv = new DataView(buf);
    let pos = 8;
    const jsonLen = dv.getUint32(pos, true); pos += 4;
    const padLen = (4 - (jsonLen % 4)) % 4;
    const meta = JSON.parse(new TextDecoder().decode(u8.subarray(pos, pos + jsonLen)));
    pos += jsonLen + padLen;

    const readArr = (Ctor, count) => {
      const bytes = count * Ctor.BYTES_PER_ELEMENT;
      const out = (pos % Ctor.BYTES_PER_ELEMENT === 0)
        ? new Ctor(buf, pos, count)
        : new Ctor(buf.slice(pos, pos + bytes));
      pos += bytes;
      return out;
    };
    const readU32 = () => {
      const v = dv.getUint32(pos, true);
      pos += 4;
      return v;
    };

    c.format = 'FLYSUB02';
    c.nNeurons = meta.n_neurons;
    c.nStaticEdges = meta.n_static;
    c.nPlasticEdges = meta.n_plastic;
    c.wSyn = meta.w_syn;
    c.fPoi = meta.f_poi;
    c.aplL = meta.apl_l;
    c.aplR = meta.apl_r;
    c.plasticLobeCounts = meta.plastic_lobe_counts || { e_gamma: 0, e_ab: 0, e_other: 0 };

    c.subToFull = readArr(Int32Array, c.nNeurons);
    c.preIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.stPost = readArr(Uint16Array, c.nStaticEdges);
    c.stCnt = readArr(Int16Array, c.nStaticEdges);

    c.plPreIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.plPre = readArr(Uint16Array, c.nPlasticEdges);
    c.plPost = readArr(Uint16Array, c.nPlasticEdges);
    c.plWInit = readArr(Float32Array, c.nPlasticEdges);
    c.plLock = readArr(Uint8Array, c.nPlasticEdges);
    c.plLobe = readArr(Uint8Array, c.nPlasticEdges); // 1=gamma, 2=ab, 0=other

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
    for (const [k, arr] of Object.entries(meta.groups || {})) {
      c.groups[k] = Uint16Array.from(arr);
    }
    c.cxReady = !!(c.groups.epg_c0 && c.groups.fc2ab_c0 && c.groups.pfl3_l_c0 && c.groups.fb1h);
    c.v4Ready = false;
    c.cxPlasticReady = false;
    return c;
  }
}

export class EventDrivenSubBrain {
  constructor(conn) {
    this.c = conn;
    // Exact LIF & plasticity constants matching fly_brain_engine.cpp & Arc 4 v4.0
    this.dt = 0.1;
    this.vRest = -52.0;
    this.vReset = -52.0;
    this.vThresh = -45.0;
    this.tauM = 20.0;
    this.tauSyn = 5.0;
    this.refStepsDefault = 22;
    this.delaySteps = 18;
    this.wakeAplGain = conn.v4Ready ? 0.0008 : 0.002;
    this.sleepAplGain = conn.v4Ready ? 0.0003 : 0.0005;
    this.aplGain = this.wakeAplGain;
    this.tauApl = 5.0;
    this.sleepMode = false;
    this.gAxSleep = 0.15;
    this.gDeSleep = 3.0;
    this.iTonSleep = 0.18;
    this.etaAbSleep = 0.001;
    this.wakeAbScale = conn.v4Ready ? 0.04 : 1.0; // 25x slow-timescale separation in Wake
    this.alphaNormWakeAb = 0.02; // Fixes exp_a4_02c SoftEINormBank Wake-2 bug
    this.tauFastAb = 750.0;
    this.tauSlowAb = 4000.0;
    this.pamAbDzHz = 4.0;
    this.ppl1AbDzHz = 0.85;
    this.pamAbSpanHz = 10.0;
    this.ppl1AbSpanHz = 5.0;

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

    // Optional v5.0 Arc 5 + Arc 7A/7B GO circuit masks (backwards-compatible with v4.bin!)
    const mkMask = (arr) => {
      const m = new Uint8Array(N);
      if (arr) for (let i = 0; i < arr.length; i++) m[arr[i]] = 1;
      return m;
    };
    this.v5Ready = Boolean(G.lplc2_l && G.dnp01_l && G.adn1 && G.dng11);
    this.isMn9R = mkMask(G.mn9_r);
    this.isFdg = mkMask(G.fdg);
    this.isDnp01 = mkMask(G.dnp01_l);
    this.isDnp04 = mkMask(G.dnp04_l);
    this.isAdn1 = mkMask(G.adn1);
    this.isAdn2 = mkMask(G.adn2);
    this.isDng11 = mkMask(G.dng11);
    this.isDng12 = mkMask(G.dng12_all);
    this.cntMn9R = 0; this.cntFdg = 0;
    this.cntDnp01 = 0; this.cntDnp04 = 0;
    this.cntAdn1 = 0; this.cntAdn2 = 0;
    this.cntDng11 = 0; this.cntDng12 = 0;

    // Optional v3.0 CX/compass + Arc 3B sleep/lobe lookups (FLYSUB02 only)
    this.epgColOf = new Int8Array(N).fill(-1);
    this.fc2ColOf = new Int8Array(N).fill(-1);
    this.isFb1h = new Uint8Array(N);
    this.isDpm = new Uint8Array(N);
    this.isMbon11 = new Uint8Array(N);
    this.isMbonGPam = new Uint8Array(N);
    this.isMbonGPpl1 = new Uint8Array(N);
    this.isMbonAbPam = new Uint8Array(N);
    this.isMbonAbPpl1 = new Uint8Array(N);
    this.isAbMbon = new Uint8Array(N);
    this.isPamAbStrict = new Uint8Array(N);
    this.isPpl1AbStrict = new Uint8Array(N);
    this.isDanAbStrict = new Uint8Array(N);
    this.isHdAb = new Uint8Array(N);
    this.isFc2Ab = new Uint8Array(N);
    this.sExcAbAnchor = new Float32Array(this.sExc0);
    this.sInhAbAnchor = new Float32Array(this.sInh0);
    if (conn.cxReady) {
      for (let col = 0; col < 8; col++) {
        const ec = G[`epg_c${col}`];
        const fc = G[`fc2ab_c${col}`];
        if (ec) for (let i = 0; i < ec.length; i++) this.epgColOf[ec[i]] = col;
        if (fc) for (let i = 0; i < fc.length; i++) this.fc2ColOf[fc[i]] = col;
      }
      if (G.fb1h) for (let i = 0; i < G.fb1h.length; i++) this.isFb1h[G.fb1h[i]] = 1;
      if (G.dpm) for (let i = 0; i < G.dpm.length; i++) this.isDpm[G.dpm[i]] = 1;
      if (G.mbon11) for (let i = 0; i < G.mbon11.length; i++) this.isMbon11[G.mbon11[i]] = 1;
      if (G.mbon_g_pam) for (let i = 0; i < G.mbon_g_pam.length; i++) this.isMbonGPam[G.mbon_g_pam[i]] = 1;
      if (G.mbon_g_ppl1) for (let i = 0; i < G.mbon_g_ppl1.length; i++) this.isMbonGPpl1[G.mbon_g_ppl1[i]] = 1;
      if (G.mbon_ab_pam) for (let i = 0; i < G.mbon_ab_pam.length; i++) {
        this.isMbonAbPam[G.mbon_ab_pam[i]] = 1;
        this.isAbMbon[G.mbon_ab_pam[i]] = 1;
      }
      if (G.mbon_ab_ppl1) for (let i = 0; i < G.mbon_ab_ppl1.length; i++) {
        this.isMbonAbPpl1[G.mbon_ab_ppl1[i]] = 1;
        this.isAbMbon[G.mbon_ab_ppl1[i]] = 1;
      }
      if (G.pam_ab_strict) for (let i = 0; i < G.pam_ab_strict.length; i++) this.isPamAbStrict[G.pam_ab_strict[i]] = 1;
      if (G.ppl1_ab_strict) for (let i = 0; i < G.ppl1_ab_strict.length; i++) this.isPpl1AbStrict[G.ppl1_ab_strict[i]] = 1;
      if (G.dan_ab_strict) for (let i = 0; i < G.dan_ab_strict.length; i++) this.isDanAbStrict[G.dan_ab_strict[i]] = 1;
      if (G.hdab_all) for (let i = 0; i < G.hdab_all.length; i++) this.isHdAb[G.hdab_all[i]] = 1;
      if (G.fc2ab_all) for (let i = 0; i < G.fc2ab_all.length; i++) this.isFc2Ab[G.fc2ab_all[i]] = 1;
    }

    // Arc 4 Sleep phasic DAN_ab traces
    this.decayFastAb = Math.exp(-dt / this.tauFastAb);
    this.alphaFastAb = 1000.0 / this.tauFastAb;
    this.decaySlowAb = Math.exp(-dt / this.tauSlowAb);
    this.alphaSlowAb = 1000.0 / this.tauSlowAb;
    this.rPamAbFast = 0; this.rPamAbSlow = 0;
    this.rPpl1AbFast = 0; this.rPpl1AbSlow = 0;
    this.pamAbSettleSum = 0; this.ppl1AbSettleSum = 0; this.abSettleSteps = 0;
    this.abWinActive = new Uint8Array(N);
    this.abStepIdx = 0;
    this.cntPamAb = 0; this.cntPpl1Ab = 0;
    this.abSleepUpdates = 0;

    // Arc 4 real 839 excitatory hDelta_ab -> FC2AB plastic goal weights
    const Ecx = conn.cxPlasticReady ? conn.nCxPlasticEdges : 0;
    this.cxWPlastic = Ecx > 0 ? new Float32Array(conn.cxPlWInit) : new Float32Array(0);
    this.cxLo = new Float32Array(Ecx);
    this.cxHi = new Float32Array(Ecx);
    this.cxBud = 0;
    for (let e = 0; e < Ecx; e++) {
      const w0 = conn.cxPlWInit[e];
      this.cxLo[e] = 0.10 * w0;
      this.cxHi[e] = 2.0 * w0;
      this.cxBud += w0;
    }
    this.rHd = new Float32Array(N);
    this.rFc = new Float32Array(N);
    this.rFb1hFast = 0;
    this.fb1hBaseHz = 28.0;
    this.decayHc = Math.exp(-dt / 100.0);
    this.alphaHc = 1000.0 / 100.0;
    this.decayFb = Math.exp(-dt / 200.0);
    this.alphaFb = 1000.0 / 200.0;
    this.cxUpdates = 0;
    this.cxLastDg = 0;
    this.tonicHdab = 0; // set to 2.2 during waking walking in worker when cxPlasticReady
    this.cntEpgCol = new Int32Array(8);
    this.cntFc2Col = new Int32Array(8);
    this.cntFb1h = 0;
    this.cntDpm = 0;
    this.cntMbon11 = 0;
    this.cntMbonGPam = 0;
    this.cntMbonGPpl1 = 0;
    this.cntMbonAbPam = 0;
    this.cntMbonAbPpl1 = 0;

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

  setAplGain(gain) {
    this.aplGain = gain;
    this.aplScale = gain * this.dt;
  }

  // Read-only offline spiking replay audit (legacy FLYSUB02 fallback).
  stepOfflineReplay(poiIdx, poiRate, poiLen, collectVisual) {
    this.step(poiIdx, poiRate, poiLen, false, collectVisual);
  }

  // Arc 4 real zero-bypass Sleep Consolidation (compartmental DAN_ab g_ax=0.15, g_de=3.0, i_ton=0.18, APL=0.0003)
  beginSleepConsolidation() {
    this.sleepMode = true;
    this.setAplGain(this.sleepAplGain);
    this.eKc.fill(0);
    this.rPamAbFast = 0; this.rPamAbSlow = 0;
    this.rPpl1AbFast = 0; this.rPpl1AbSlow = 0;
    this.pamAbSettleSum = 0; this.ppl1AbSettleSum = 0; this.abSettleSteps = 0;
    this.abWinActive.fill(0);
    this.abStepIdx = 0;
    this.abSleepUpdates = 0;
    this.resetActivityOnly();
  }

  lockSleepBaseline() {
    const den = Math.max(1, this.abSettleSteps);
    const pm = this.pamAbSettleSum / den;
    const lm = this.ppl1AbSettleSum / den;
    this.rPamAbSlow = pm; this.rPamAbFast = pm;
    this.rPpl1AbSlow = lm; this.rPpl1AbFast = lm;
  }

  snapshotAbAnchors() {
    const wp = this.wPlastic, wSign = this.wSign;
    for (let i = 0; i < this.mbonAllIdx.length; i++) {
      const m = this.mbonAllIdx[i];
      if (!this.isAbMbon[m]) continue;
      const edges = this.mbonInEdges[m];
      let se = 0, si = 0;
      for (let j = 0; j < edges.length; j++) {
        const e = edges[j];
        const wa = Math.abs(wp[e]);
        if (wSign[e] > 0) se += wa; else si += wa;
      }
      this.sExcAbAnchor[m] = se;
      this.sInhAbAnchor[m] = si;
    }
  }

  endSleepConsolidation() {
    this.snapshotAbAnchors();
    this.sleepMode = false;
    this.setAplGain(this.wakeAplGain);
    this.abWinActive.fill(0);
    this.resetActivityOnly();
  }

  // Exact E_gamma wipe (max|ΔE_gamma| == 0.0 vs naive init; E_ab untouched!)
  wipeGammaMemory() {
    const lobe = this.c.plLobe;
    let wiped = 0;
    if (lobe) {
      const wi = this.c.plWInit, wp = this.wPlastic;
      for (let e = 0; e < wp.length; e++) {
        if (lobe[e] === 1) {
          wp[e] = wi[e];
          wiped++;
        }
      }
    }
    this.resetActivityOnly();
    return {
      wipedEdges: wiped,
      lobeMem: this.computeOdorMemoryByLobe(),
      mem: this.computeOdorMemory(),
    };
  }

  // Exact Arc 4 exp_a4_04a zero-bridge hDelta_ab -> FC2AB spatial goal writer
  updateCxGoalWeights(inContact, etaMag = 0.08) {
    if (!this.c.cxPlasticReady || !inContact) { this.cxLastDg = 0; return 0; }
    const deltaDa = this.rFb1hFast - this.fb1hBaseHz;
    const dgRew = Math.max(0, Math.min(1, (-deltaDa - 15.0) / 30.0));
    const dgPun = Math.max(0, Math.min(1, (deltaDa - 7.0) / 15.0));
    const dg = dgRew - dgPun;
    this.cxLastDg = dg;
    if (Math.abs(dg) <= 0.0) return 0;

    const G = this.c.groups;
    const hdAll = G.hdab_all, fcAll = G.fc2ab_all;
    if (!hdAll?.length || !fcAll?.length) return 0;
    let hdSum = 0, fcSum = 0;
    for (let i = 0; i < hdAll.length; i++) hdSum += this.rHd[hdAll[i]];
    for (let i = 0; i < fcAll.length; i++) fcSum += this.rFc[fcAll[i]];
    const pm = Math.max(1.0, hdSum / hdAll.length);
    const fm = Math.max(0.5, fcSum / fcAll.length);

    const cxW = this.cxWPlastic, cxW0 = this.c.cxPlWInit;
    const cxPre = this.c.cxPlPre, cxPost = this.c.cxPlPost;
    const lo = this.cxLo, hi = this.cxHi;
    let sumW = 0;
    for (let e = 0; e < cxW.length; e++) {
      const pp = Math.max(0, this.rHd[cxPre[e]] / (pm + 10.0));
      const pc = (this.rFc[cxPost[e]] - fm) / (fm + 2.0);
      let nw = cxW[e] + etaMag * dg * (pp * pc) * cxW0[e] * 4.0 - 0.005 * (cxW[e] - cxW0[e]);
      if (nw < lo[e]) nw = lo[e]; else if (nw > hi[e]) nw = hi[e];
      cxW[e] = nw;
      sumW += nw;
    }
    const scl = this.cxBud / Math.max(1e-9, sumW);
    for (let e = 0; e < cxW.length; e++) {
      let nw = cxW[e] * scl;
      if (nw < lo[e]) nw = lo[e]; else if (nw > hi[e]) nw = hi[e];
      cxW[e] = nw;
    }
    this.cxUpdates++;
    return dg;
  }

  stepSleepConsolidate(poiIdx, poiRate, poiLen, plasticityEnabled, collectVisual) {
    this.step(poiIdx, poiRate, poiLen, false, collectVisual, plasticityEnabled);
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
    this.cntMn9R = 0; this.cntFdg = 0;
    this.cntDnp01 = 0; this.cntDnp04 = 0;
    this.cntAdn1 = 0; this.cntAdn2 = 0;
    this.cntDng11 = 0; this.cntDng12 = 0;
    this.cntEpgCol.fill(0); this.cntFc2Col.fill(0);
    this.cntFb1h = 0; this.cntDpm = 0; this.cntMbon11 = 0;
    this.cntMbonGPam = 0; this.cntMbonGPpl1 = 0;
    this.cntMbonAbPam = 0; this.cntMbonAbPpl1 = 0;
    this.cntPamAb = 0; this.cntPpl1Ab = 0;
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
    this.sleepMode = false;
    this.setAplGain(this.wakeAplGain);
    this.sExcAbAnchor.set(this.sExc0);
    this.sInhAbAnchor.set(this.sInh0);
    this.rPamAbFast = 0; this.rPamAbSlow = 0;
    this.rPpl1AbFast = 0; this.rPpl1AbSlow = 0;
    this.pamAbSettleSum = 0; this.ppl1AbSettleSum = 0; this.abSettleSteps = 0;
    this.abWinActive.fill(0);
    this.abStepIdx = 0;
    this.abSleepUpdates = 0;
    if (this.c.cxPlasticReady) {
      this.cxWPlastic.set(this.c.cxPlWInit);
    }
    this.rHd.fill(0);
    this.rFc.fill(0);
    this.rFb1hFast = 0;
    this.cxUpdates = 0;
    this.cxLastDg = 0;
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

  computeOdorMemoryByLobe() {
    if (!this.c.plLobe) return { g1: 0, g2: 0, ab1: 0, ab2: 0 };
    const wp = this.wPlastic, wi = this.c.plWInit;
    const pre = this.c.plPre, tag = this.kcOdorTag, lobe = this.c.plLobe;
    const mbon = this.mbonAllIdx;
    let p1g = 0, l1g = 0, p1g0 = 0, l1g0 = 0, p2g = 0, l2g = 0, p2g0 = 0, l2g0 = 0;
    let p1a = 0, l1a = 0, p1a0 = 0, l1a0 = 0, p2a = 0, l2a = 0, p2a0 = 0, l2a0 = 0;
    for (let i = 0; i < mbon.length; i++) {
      const m = mbon[i];
      const isP = this.isKeyedMbon[m] === 1;
      const edges = this.mbonInEdges[m];
      for (let j = 0; j < edges.length; j++) {
        const e = edges[j];
        const lb = lobe[e];
        if (lb !== 1 && lb !== 2) continue;
        const t = tag[pre[e]];
        if (t !== 1 && t !== 2) continue;
        const wa = Math.abs(wp[e]), w0 = Math.abs(wi[e]);
        if (lb === 1) {
          if (t === 1) { if (isP) { p1g += wa; p1g0 += w0; } else { l1g += wa; l1g0 += w0; } }
          else { if (isP) { p2g += wa; p2g0 += w0; } else { l2g += wa; l2g0 += w0; } }
        } else {
          if (t === 1) { if (isP) { p1a += wa; p1a0 += w0; } else { l1a += wa; l1a0 += w0; } }
          else { if (isP) { p2a += wa; p2a0 += w0; } else { l2a += wa; l2a0 += w0; } }
        }
      }
    }
    const clamp = (x) => (x < -1 ? -1 : x > 1 ? 1 : x);
    const ratio = (v, v0) => (v0 > 1e-6 ? v / v0 : 1);
    return {
      g1: clamp((ratio(l1g, l1g0) - ratio(p1g, p1g0)) * 4.5),
      g2: clamp((ratio(l2g, l2g0) - ratio(p2g, p2g0)) * 4.5),
      ab1: clamp((ratio(l1a, l1a0) - ratio(p1a, p1a0)) * 4.5),
      ab2: clamp((ratio(l2a, l2a0) - ratio(p2a, p2a0)) * 4.5),
    };
  }

  decodeCompass(winS) {
    if (!this.c.cxReady || winS <= 0) return null;
    const G = this.c.groups;
    const epgHz = new Array(8);
    const fc2Hz = new Array(8);
    let es = 0, ec = 0, et = 0, fs = 0, fc = 0, ft = 0;
    for (let col = 0; col < 8; col++) {
      const ang = col * 45 * Math.PI / 180;
      const eh = this.cntEpgCol[col] / (winS * Math.max(1, G[`epg_c${col}`]?.length || 1));
      const fh = this.cntFc2Col[col] / (winS * Math.max(1, G[`fc2ab_c${col}`]?.length || 1));
      epgHz[col] = eh; fc2Hz[col] = fh;
      es += eh * Math.sin(ang); ec += eh * Math.cos(ang); et += eh;
      fs += fh * Math.sin(ang); fc += fh * Math.cos(ang); ft += fh;
    }
    return {
      epgHz, fc2Hz,
      epgDeg: et > 1e-6 ? Math.atan2(es, ec) * 180 / Math.PI : 0,
      epgR: et > 1e-6 ? Math.hypot(es, ec) / et : 0,
      fc2Deg: ft > 1e-6 ? Math.atan2(fs, fc) * 180 / Math.PI : 0,
      fc2R: ft > 1e-6 ? Math.hypot(fs, fc) / ft : 0,
      fb1hHz: this.cntFb1h / (winS * Math.max(1, G.fb1h?.length || 1)),
      dpmHz: this.cntDpm / (winS * Math.max(1, G.dpm?.length || 1)),
      mbon11Hz: this.cntMbon11 / (winS * Math.max(1, G.mbon11?.length || 1)),
    };
  }

  softNormalizeEi(abOnly = false) {
    const mbon = this.mbonAllIdx;
    const wp = this.wPlastic, wSign = this.wSign, wMax = this.wMax;
    const isAb = this.isAbMbon;
    const sE0 = this.sExc0, sI0 = this.sInh0;
    const sEAb = this.sExcAbAnchor, sIAb = this.sInhAbAnchor;
    for (let i = 0; i < mbon.length; i++) {
      const m = mbon[i];
      if (abOnly && (!isAb[m] || !this.abWinActive[m])) continue;
      if (!abOnly && this.c.v4Ready && isAb[m]) {
        // Gentle anchor toward post-sleep S_excAbAnchor (fixes exp_a4_02c Wake-2 drift bug!)
        const alpha = this.alphaNormWakeAb;
        const edges = this.mbonInEdges[m];
        let se = 0, si = 0;
        for (let j = 0; j < edges.length; j++) {
          const e = edges[j];
          const wa = Math.abs(wp[e]);
          if (wSign[e] > 0) se += wa; else si += wa;
        }
        let re = 1, ri = 1;
        if (sEAb[m] > 1e-6 && se > 1e-6) {
          let q = sEAb[m] / se;
          if (q < 0.5) q = 0.5; else if (q > 2.0) q = 2.0;
          re = 1.0 + alpha * (q - 1.0);
        }
        if (sIAb[m] > 1e-6 && si > 1e-6) {
          let q = sIAb[m] / si;
          if (q < 0.5) q = 0.5; else if (q > 2.0) q = 2.0;
          ri = 1.0 + alpha * (q - 1.0);
        }
        for (let j = 0; j < edges.length; j++) {
          const e = edges[j];
          const wa = Math.abs(wp[e]);
          const nv = wa * (wSign[e] > 0 ? re : ri);
          wp[e] = (nv > wMax[e] ? wMax[e] : nv) * wSign[e];
        }
        continue;
      }
      const alpha = this.alphaNorm;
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
    if (abOnly) this.abWinActive.fill(0);
  }

  step(poiIdx, poiRate, poiLen, doPlasticity, collectVisual, sleepConsolidatePlasticity = undefined) {
    const c = this.c;
    const ws = c.wSyn;
    const jfrac = this.jitterFrac;
    const preIndptr = c.preIndptr, stPost = c.stPost, stCnt = c.stCnt;
    const danRole = this.sleepMode ? c.stDanRole : null;
    const gAxS = this.gAxSleep, gDeS = this.gDeSleep;
    const plPreIndptr = c.plPreIndptr, plPost = c.plPost, wp = this.wPlastic;
    const cxPl = c.cxPlasticReady;
    const cxPreIndptr = cxPl ? c.cxPlPreIndptr : null;
    const cxPost = cxPl ? c.cxPlPost : null;
    const cxW = cxPl ? this.cxWPlastic : null;
    const g = this.g, v = this.v, ref = this.refCnt;

    // 1. Pop delayed spikes and propagate ONLY outgoing edges of neurons that fired
    const del = this.delayBuf[this.delayPtr];
    for (let di = 0; di < del.length; di++) {
      const pre = del[di];
      const s0 = preIndptr[pre], s1 = preIndptr[pre + 1];
      if (!danRole) {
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
      } else {
        for (let e = s0; e < s1; e++) {
          const post = stPost[e];
          const dr = danRole[e];
          const mul = dr === 1 ? gAxS : (dr === 2 ? gDeS : 1.0);
          g[post] += stCnt[e] * ws * mul;
          if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
        }
      }
      const p0 = plPreIndptr[pre], p1 = plPreIndptr[pre + 1];
      for (let e = p0; e < p1; e++) {
        const post = plPost[e];
        g[post] += wp[e];
        if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
      }
      if (cxPl) {
        const x0 = cxPreIndptr[pre], x1 = cxPreIndptr[pre + 1];
        for (let e = x0; e < x1; e++) {
          const post = cxPost[e];
          g[post] += cxW[e];
          if (!this.nodeInActive[post]) { this.nodeInActive[post] = 1; this.activeNodes[this.activeLen++] = post; }
        }
      }
    }
    del.length = 0;

    // 1b. Uniform compartmental tonic drive (Sleep DAN_ab i_ton=0.18, Wake hDelta_ab TONIC_G=2.2)
    if (this.sleepMode && c.groups.dan_ab_strict) {
      const da = c.groups.dan_ab_strict;
      const iton = this.iTonSleep;
      for (let i = 0; i < da.length; i++) {
        const id = da[i];
        g[id] += iton;
        if (!this.nodeInActive[id]) { this.nodeInActive[id] = 1; this.activeNodes[this.activeLen++] = id; }
      }
    } else if (!this.sleepMode && this.tonicHdab > 0 && c.groups.hdab_all) {
      const ha = c.groups.hdab_all;
      const tg = this.tonicHdab;
      for (let i = 0; i < ha.length; i++) {
        const id = ha[i];
        g[id] += tg;
        if (!this.nodeInActive[id]) { this.nodeInActive[id] = 1; this.activeNodes[this.activeLen++] = id; }
      }
    }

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
        if (this.v5Ready) {
          if (this.isMn9R[id]) this.cntMn9R++;
          if (this.isFdg[id]) this.cntFdg++;
          if (this.isDnp01[id]) this.cntDnp01++;
          if (this.isDnp04[id]) this.cntDnp04++;
          if (this.isAdn1[id]) this.cntAdn1++;
          if (this.isAdn2[id]) this.cntAdn2++;
          if (this.isDng11[id]) this.cntDng11++;
          if (this.isDng12[id]) this.cntDng12++;
        }
        if (this.c.cxReady) {
          const ec = this.epgColOf[id]; if (ec >= 0) this.cntEpgCol[ec]++;
          const fc = this.fc2ColOf[id]; if (fc >= 0) this.cntFc2Col[fc]++;
          if (this.isFb1h[id]) this.cntFb1h++;
          if (this.isDpm[id]) this.cntDpm++;
          if (this.isMbon11[id]) this.cntMbon11++;
          if (this.isMbonGPam[id]) this.cntMbonGPam++;
          if (this.isMbonGPpl1[id]) this.cntMbonGPpl1++;
          if (this.isMbonAbPam[id]) this.cntMbonAbPam++;
          if (this.isMbonAbPpl1[id]) this.cntMbonAbPpl1++;
        }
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
    let nPamSpk = 0, nPpl1Spk = 0, nPamAbSpk = 0, nPpl1AbSpk = 0, nFb1hSpk = 0;
    const aplWL = this.aplInWNode[0], aplWR = this.aplInWNode[1];
    const pamArr = c.groups.pam_dan, ppl1Arr = c.groups.ppl1_dan;
    const aHc = this.alphaHc;
    for (let i = 0; i < del.length; i++) {
      const id = del[i];
      driveL += aplWL[id];
      driveR += aplWR[id];
      if (binarySearchSorted(pamArr, id)) { nPamSpk++; this.cntPamDan++; }
      if (binarySearchSorted(ppl1Arr, id)) { nPpl1Spk++; this.cntPpl1Dan++; }
      if (this.isPamAbStrict[id]) { nPamAbSpk++; this.cntPamAb++; }
      if (this.isPpl1AbStrict[id]) { nPpl1AbSpk++; this.cntPpl1Ab++; }
      if (this.isFb1h[id]) nFb1hSpk++;
      if (cxPl && this.isHdAb[id]) this.rHd[id] += aHc;
      if (cxPl && this.isFc2Ab[id]) this.rFc[id] += aHc;
    }
    this.aplState[0] += driveL * this.aplScale;
    this.aplState[1] += driveR * this.aplScale;

    if (cxPl && c.groups.hdab_all && c.groups.fc2ab_all) {
      const dHc = this.decayHc;
      const ha = c.groups.hdab_all, fa = c.groups.fc2ab_all;
      for (let i = 0; i < ha.length; i++) this.rHd[ha[i]] *= dHc;
      for (let i = 0; i < fa.length; i++) this.rFc[fa[i]] *= dHc;
      const nFb = Math.max(1, c.groups.fb1h?.length || 1);
      this.rFb1hFast = this.rFb1hFast * this.decayFb + (nFb1hSpk / nFb) * this.alphaFb;
    }

    // Arc 4 Sleep consolidation phasic DAN_ab update (zero taste, zero external DANs!)
    if (this.sleepMode && c.v4Ready) {
      const nPa = Math.max(1, c.groups.pam_ab_strict.length);
      const nPl = Math.max(1, c.groups.ppl1_ab_strict.length);
      const pamNowAb = nPamAbSpk / nPa;
      const ppl1NowAb = nPpl1AbSpk / nPl;
      this.rPamAbFast = this.rPamAbFast * this.decayFastAb + pamNowAb * this.alphaFastAb;
      this.rPamAbSlow = this.rPamAbSlow * this.decaySlowAb + pamNowAb * this.alphaSlowAb;
      this.rPpl1AbFast = this.rPpl1AbFast * this.decayFastAb + ppl1NowAb * this.alphaFastAb;
      this.rPpl1AbSlow = this.rPpl1AbSlow * this.decaySlowAb + ppl1NowAb * this.alphaSlowAb;
      const invDt = 1000.0 / this.dt;
      this.pamAbSettleSum += pamNowAb * invDt;
      this.ppl1AbSettleSum += ppl1NowAb * invDt;
      this.abSettleSteps++;

      if (sleepConsolidatePlasticity === true) {
        const ppl1Diff = this.rPpl1AbFast - this.rPpl1AbSlow;
        const pamDiff = this.rPamAbFast - this.rPamAbSlow;
        const dlPos = Math.max(0, Math.min(1, (ppl1Diff - this.ppl1AbDzHz) / this.ppl1AbSpanHz));
        const dlNeg = Math.max(0, Math.min(1, (-ppl1Diff - this.ppl1AbDzHz) / this.ppl1AbSpanHz));
        const dpPos = Math.max(0, Math.min(1, (pamDiff - this.pamAbDzHz) / this.pamAbSpanHz));
        const uRew = Math.max(0, Math.min(1, dpPos + dlNeg));
        const uPun = dlPos;
        if (uRew > 0 || uPun > 0) {
          const lobe = c.plLobe;
          const plPre = c.plPre, wMax = this.wMax, wSign = this.wSign;
          const etaS = this.etaAbSleep;
          const betaR = this.betaRec;
          for (let i = 0; i < this.mbonAllIdx.length; i++) {
            const m = this.mbonAllIdx[i];
            if (!this.isAbMbon[m]) continue;
            const isP = this.isMbonAbPam[m] === 1;
            const drive = isP ? (uPun * betaR - uRew) : (uRew * betaR - uPun);
            if (Math.abs(drive) < 1e-6) continue;
            const edges = this.mbonInEdges[m];
            let mTouched = 0;
            for (let j = 0; j < edges.length; j++) {
              const e = edges[j];
              if (lobe[e] !== 2) continue; // STRICT: E_gamma (lobe===1) stays bit-exact frozen!
              const ep = Math.min(15.0, this.eKc[plPre[e]]);
              if (ep < 1e-4) continue;
              const oldW = wp[e];
              const mag = Math.max(0, Math.min(wMax[e], oldW * wSign[e] + etaS * ep * drive));
              const newW = mag * wSign[e];
              const adw = Math.abs(newW - oldW);
              if (adw > 1e-6) {
                this.dwAccum += adw;
                mTouched = 1;
                if (collectVisual && this.rewiredAccum.length < 120 && adw > 3e-5) {
                  this.rewiredAccum.push([plPre[e], m, isP ? 1 : 2]);
                }
              }
              wp[e] = newW;
            }
            if (mTouched) { this.abWinActive[m] = 1; this.abSleepUpdates++; }
          }
        }
      }
      this.abStepIdx++;
      if (sleepConsolidatePlasticity === true && (this.abStepIdx % 100) === 0) {
        this.softNormalizeEi(true);
      }
    }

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
        const lobeArr = c.plLobe;
        const wakeAbScl = this.wakeAbScale;
        for (let j = 0; j < edges.length; j++) {
          const e = edges[j];
          const ek = eKc[plPre[e]];
          if (ek < 1e-4) continue;
          const oldW = wp[e];
          const wa = Math.abs(oldW);
          let wr = wa / wMax[e];
          if (wr > 1) wr = 1; else if (wr < 0) wr = 0;
          const dmag = (-ltdD * wr + betaRec * recD * (1.0 - wr)) * ek;
          const lobeScl = (lobeArr && lobeArr[e] === 2) ? wakeAbScl : 1.0;
          const nv = wa + (stepScl * lobeScl) * dmag;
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
