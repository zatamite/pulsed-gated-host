// maleCnsEngine.js — Compact Event-Driven LIF Engine for Real MaleCNS v1.0 Brain+VNC (MCSUB01)
// Zero backpropagation, zero weight edits, zero manual CPGs, zero DC subtraction.
// Strictly separate from frozen FlyWire v783 brainEngine.js (zero v5.0 regressions!).

export class MaleCNSSubConnectome {
  static fromArrayBuffer(buf) {
    const u8 = new Uint8Array(buf);
    const magic = String.fromCharCode(...u8.subarray(0, 7));
    if (magic !== 'MCSUB01') {
      throw new Error(`Invalid MaleCNS sub-connectome magic: ${magic}`);
    }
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

    const c = new MaleCNSSubConnectome();
    c.meta = meta;
    c.format = 'MCSUB01';
    c.nNeurons = meta.n_neurons;
    c.nEdges = meta.n_edges;
    c.wSyn = meta.w_syn;
    c.fPoi = meta.f_poi;
    c.epgThetaDeg = Float32Array.from(meta.epg_theta_deg || []);
    c.fc2ThetaDeg = Float32Array.from(meta.fc2_theta_deg || []);
    c.groups = {};
    for (const [k, arr] of Object.entries(meta.groups || {})) {
      c.groups[k] = Uint16Array.from(arr);
    }

    c.subToFull = readArr(Int32Array, c.nNeurons);
    c.preIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.stPost = readArr(Uint16Array, c.nEdges);
    c.stCnt = readArr(Int16Array, c.nEdges);
    c.pos3d = readArr(Float32Array, c.nNeurons * 3);
    c.roleTag = readArr(Uint8Array, c.nNeurons);
    return c;
  }
}

class Rng32 {
  constructor(seed = 42) { this.s = seed >>> 0; }
  u01() {
    let t = (this.s += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
}

export class EventDrivenMaleCNSBrain {
  constructor(conn, seed = 42) {
    this.c = conn;
    this.dt = 0.1;
    this.vRest = -52.0;
    this.vReset = -52.0;
    this.vThresh = -45.0;
    this.tauM = 20.0;
    this.tauSyn = 5.0;
    this.refSteps = 22;
    this.delaySteps = 18;
    this.aM = Math.exp(-this.dt / this.tauM);
    this.aS = Math.exp(-this.dt / this.tauSyn);
    this.cGs = (this.tauSyn / (this.tauM - this.tauSyn)) * (this.aM - this.aS);
    this.poiWeight = conn.wSyn * conn.fPoi;

    const N = conn.nNeurons;
    this.v = new Float32Array(N).fill(this.vRest);
    this.g = new Float32Array(N);
    this.ref = new Int16Array(N);
    this.inActive = new Uint8Array(N);
    this.active = new Int32Array(N);
    this.activeLen = 0;
    this.isPoi = new Uint8Array(N);
    this.delayBuf = Array.from({ length: this.delaySteps }, () => []);
    this.delayPtr = 0;
    this.rng = new Rng32(seed);
    this.spikeAccum = [];

    // Precompute group masks for O(1) spike counting
    const G = conn.groups;
    this.groupMasks = {};
    this.counts = {};
    this.tracked = [
      'dnp01_gf', 'dnp04', 'ttmn', 'dlmn_ab', 'dlmn_cf', 'dvmn',
      'adn1', 'adn2', 'dng11', 't1_leg', 't2_leg', 't3_leg',
      'pip10', 'dpr1', 'vms11_16', 'wing_steer', 'mn9',
      'pfl3_l', 'pfl3_r', 'dna02_l', 'dna02_r',
    ];
    for (const k of this.tracked) {
      const m = new Uint8Array(N);
      const arr = G[k] || [];
      for (let i = 0; i < arr.length; i++) m[arr[i]] = 1;
      this.groupMasks[k] = m;
      this.counts[k] = 0;
    }
  }

  reset() {
    this.v.fill(this.vRest);
    this.g.fill(0);
    this.ref.fill(0);
    this.inActive.fill(0);
    this.activeLen = 0;
    this.isPoi.fill(0);
    for (let i = 0; i < this.delaySteps; i++) this.delayBuf[i].length = 0;
    this.delayPtr = 0;
    this.resetWindow();
  }

  resetWindow() {
    for (const k of this.tracked) this.counts[k] = 0;
    this.spikeAccum.length = 0;
  }

  step(poiIdx, poiRate, poiLen, collectSpikes = false) {
    const c = this.c;
    const prePtr = c.preIndptr, postArr = c.stPost, cntArr = c.stCnt, ws = c.wSyn;
    const g = this.g, v = this.v, ref = this.ref;
    const inA = this.inActive, act = this.active;

    const del = this.delayBuf[this.delayPtr];
    for (let di = 0; di < del.length; di++) {
      const pre = del[di];
      const s0 = prePtr[pre], s1 = prePtr[pre + 1];
      for (let e = s0; e < s1; e++) {
        const post = postArr[e];
        g[post] += cntArr[e] * ws;
        if (!inA[post]) { inA[post] = 1; act[this.activeLen++] = post; }
      }
    }
    del.length = 0;

    const dtSec = this.dt * 1e-3;
    const isPoi = this.isPoi;
    for (let i = 0; i < poiLen; i++) {
      const idx = poiIdx[i];
      const hz = poiRate[i];
      if (hz > 0) {
        isPoi[idx] = 1;
        const p = hz * dtSec;
        if (this.rng.u01() < (p > 1 ? 1 : p)) {
          v[idx] += this.poiWeight;
          if (!inA[idx]) { inA[idx] = 1; act[this.activeLen++] = idx; }
        }
      }
    }

    const aM = this.aM, aS = this.aS, cGs = this.cGs;
    const vRest = this.vRest, vReset = this.vReset, vThresh = this.vThresh;
    const nextPtr = (this.delayPtr + 1) % this.delaySteps;
    const nextDel = this.delayBuf[nextPtr];
    let writeLen = 0;
    for (let ai = 0; ai < this.activeLen; ai++) {
      const i = act[ai];
      if (ref[i] > 0) {
        ref[i]--;
        v[i] = vReset;
        g[i] *= aS;
        act[writeLen++] = i;
        continue;
      }
      const vi = vRest + (v[i] - vRest) * aM + g[i] * cGs;
      const gi = g[i] * aS;
      if (vi >= vThresh) {
        v[i] = vReset;
        g[i] = 0;
        ref[i] = this.refSteps;
        nextDel.push(i);
        if (collectSpikes && this.spikeAccum.length < 1800) this.spikeAccum.push(i);
        for (let t = 0; t < this.tracked.length; t++) {
          const k = this.tracked[t];
          if (this.groupMasks[k][i]) this.counts[k]++;
        }
        act[writeLen++] = i;
      } else {
        v[i] = vi;
        g[i] = gi;
        if (Math.abs(vi - vRest) > 1e-4 || Math.abs(gi) > 1e-4 || isPoi[i]) {
          act[writeLen++] = i;
        } else {
          inA[i] = 0;
        }
      }
      isPoi[i] = 0;
    }
    this.activeLen = writeLen;
    this.delayPtr = nextPtr;
  }

  getRatesHz(durSec) {
    const G = this.c.groups;
    const out = {};
    for (const k of this.tracked) {
      const n = Math.max(1, (G[k] || []).length);
      out[k] = this.counts[k] / (Math.max(1e-6, durSec) * n);
    }
    return out;
  }
}
