// dualBrainEngine.js — Real-Time Event-Driven Engine for BOTH Female (FlyWire v783)
// & Male (MaleCNS v1.0) Live Connectomes (DUALB01 binary format).
// Zero backprop, zero weight edits, zero fake if/else firing outputs.

export class DualSubConnectome {
  static fromArrayBuffer(buf) {
    const u8 = new Uint8Array(buf);
    const magic = String.fromCharCode(...u8.subarray(0, 7));
    if (magic !== 'DUALB01') {
      throw new Error(`Invalid DUALB01 sub-connectome magic: ${magic}`);
    }
    const dv = new DataView(buf);
    let pos = 8;
    const jsonLen = dv.getUint32(pos, true);
    pos += 4;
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

    const c = new DualSubConnectome();
    c.meta = meta;
    c.sex = meta.sex || 'unknown';
    c.connectome = meta.connectome || '';
    c.nNeurons = meta.n_neurons;
    c.nEdges = meta.n_edges;
    c.wSyn = meta.w_syn || 0.275;
    c.fPoi = meta.f_poi || 250.0;
    c.mode = meta.mode || 'lif'; // 'lif' (v783) | 'coba' (MaleCNS)
    c.gUnitE = meta.g_unit_e || 0.0053;
    c.gUnitI = meta.g_unit_i || 0.0072;
    c.tracked = meta.tracked || Object.keys(meta.groups || {});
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

export class DualBrainInstance {
  constructor(conn, seed = 42) {
    this.c = conn;
    this.dt = 0.1; // ms
    this.vRest = -52.0;
    this.vReset = -52.0;
    this.vThresh = -45.0;
    this.tauM = 20.0;
    this.tauSyn = 5.0;
    this.E_e = 0.0;
    this.E_i = -80.0;
    this.refSteps = 22;
    this.delaySteps = 18;
    this.aM = Math.exp(-this.dt / this.tauM);
    this.aS = Math.exp(-this.dt / this.tauSyn);
    this.cGs = (this.tauSyn / (this.tauM - this.tauSyn)) * (this.aM - this.aS);
    this.poiWeight = conn.wSyn * conn.fPoi;

    const N = conn.nNeurons;
    this.v = new Float32Array(N).fill(this.vRest);
    this.g = new Float32Array(N);      // LIF mode signed current
    this.ge = new Float32Array(N);     // COBA mode exc conductance
    this.gi = new Float32Array(N);     // COBA mode inh conductance
    this.ref = new Int16Array(N);
    this.inActive = new Uint8Array(N);
    this.active = new Int32Array(N);
    this.activeLen = 0;
    this.isPoi = new Uint8Array(N);
    this.delayBuf = Array.from({ length: this.delaySteps }, () => []);
    this.delayPtr = 0;
    this.rng = new Rng32(seed);
    this.spikeAccum = [];
    this.edgeAccum = [];
    this.totalSpikes = 0;

    this.groupMasks = {};
    this.counts = {};
    for (const k of conn.tracked) {
      const m = new Uint8Array(N);
      const arr = conn.groups[k] || [];
      for (let i = 0; i < arr.length; i++) m[arr[i]] = 1;
      this.groupMasks[k] = m;
      this.counts[k] = 0;
    }

    // Optional soft gain scaling for sub-connectome calibration (does NOT alter edge signs/relative weights)
    this.wScale = conn.meta.w_scale || 1.0;
    this.isCoba = conn.mode === 'coba';
    // Optional post-synaptic R_in row scale (packed in meta if present, else 1.0)
    this.rinScale = conn.meta.rin_scale ? Float32Array.from(conn.meta.rin_scale) : null;
  }

  reset() {
    this.v.fill(this.vRest);
    this.g.fill(0);
    this.ge.fill(0);
    this.gi.fill(0);
    this.ref.fill(0);
    this.inActive.fill(0);
    this.activeLen = 0;
    this.isPoi.fill(0);
    for (let i = 0; i < this.delaySteps; i++) this.delayBuf[i].length = 0;
    this.delayPtr = 0;
    this.resetWindow();
  }

  resetWindow() {
    this.spikeAccum.length = 0;
    this.edgeAccum.length = 0;
    this.totalSpikes = 0;
    for (const k of this.c.tracked) this.counts[k] = 0;
  }

  _activate(i) {
    if (!this.inActive[i]) {
      this.inActive[i] = 1;
      this.active[this.activeLen++] = i;
    }
  }

  step(poiIdx, poiRate, poiLen, collectSpikes = false) {
    const c = this.c;
    const { preIndptr, stPost, stCnt, wSyn } = c;
    const pScale = this.dt * 1e-3;
    const effW = wSyn * this.wScale;

    this.isPoi.fill(0);
    for (let k = 0; k < poiLen; k++) {
      const i = poiIdx[k];
      this.isPoi[i] = 1;
      this._activate(i);
    }

    const v = this.v, g = this.g, ge = this.ge, gi = this.gi, ref = this.ref;
    const inActive = this.inActive, active = this.active;
    const aM = this.aM, aS = this.aS, cGs = this.cGs;
    const vRest = this.vRest, vReset = this.vReset, vThresh = this.vThresh;
    const isCoba = this.isCoba;
    const gUE = c.gUnitE * this.wScale;
    const gUI = c.gUnitI * this.wScale;
    const rin = this.rinScale;

    // Deliver delayed spikes from 1.8 ms ago
    const delList = this.delayBuf[this.delayPtr];
    if (delList.length > 0) {
      for (let d = 0; d < delList.length; d++) {
        const pre = delList[d];
        const s0 = preIndptr[pre], s1 = preIndptr[pre + 1];
        for (let e = s0; e < s1; e++) {
          const post = stPost[e];
          const cnt = stCnt[e];
          const rMul = rin ? rin[post] : 1.0;
          if (isCoba) {
            if (cnt > 0) ge[post] += cnt * gUE * rMul;
            else if (cnt < 0) gi[post] += (-cnt) * gUI * rMul;
          } else {
            g[post] += cnt * effW * rMul;
          }
          if (collectSpikes && this.edgeAccum.length < 240 && Math.abs(cnt) >= 3) {
            this.edgeAccum.push(pre, post, cnt > 0 ? 1 : -1);
          }
          if (!inActive[post]) {
            inActive[post] = 1;
            active[this.activeLen++] = post;
          }
        }
      }
      delList.length = 0;
    }

    // Update active membrane states
    const dtOverTau = this.dt / this.tauM;
    let writePtr = 0;
    for (let a = 0; a < this.activeLen; a++) {
      const i = active[a];
      if (ref[i] > 0) {
        ref[i]--;
        if (isCoba) {
          ge[i] *= aS;
          gi[i] *= aS;
        } else {
          g[i] *= aS;
        }
        active[writePtr++] = i;
        continue;
      }
      if (isCoba) {
        const gTot = 1.0 + ge[i] + gi[i];
        const vInf = (vRest + ge[i] * this.E_e + gi[i] * this.E_i) / gTot;
        v[i] = vInf + (v[i] - vInf) * Math.exp(-dtOverTau * gTot);
        ge[i] *= aS;
        gi[i] *= aS;
        const quiet = Math.abs(v[i] - vRest) < 0.01 && ge[i] < 1e-4 && gi[i] < 1e-4 && !this.isPoi[i];
        if (quiet) {
          v[i] = vRest; ge[i] = 0; gi[i] = 0; inActive[i] = 0;
        } else {
          active[writePtr++] = i;
        }
      } else {
        v[i] = vRest + (v[i] - vRest) * aM + g[i] * cGs;
        g[i] *= aS;
        const quiet = Math.abs(v[i] - vRest) < 0.01 && Math.abs(g[i]) < 0.01 && !this.isPoi[i];
        if (quiet) {
          v[i] = vRest; g[i] = 0; inActive[i] = 0;
        } else {
          active[writePtr++] = i;
        }
      }
    }
    this.activeLen = writePtr;

    // External Poisson sensory input
    const pw = this.poiWeight;
    for (let k = 0; k < poiLen; k++) {
      const i = poiIdx[k];
      const hz = poiRate[k];
      if (hz <= 0) continue;
      if (this.rng.u01() < hz * pScale) {
        v[i] += pw;
      }
    }

    // Threshold crossing
    const fired = this.delayBuf[this.delayPtr];
    const tracked = c.tracked;
    for (let a = 0; a < this.activeLen; a++) {
      const i = active[a];
      if (v[i] > vThresh && ref[i] <= 0) {
        v[i] = vReset;
        if (isCoba) { ge[i] = 0; gi[i] = 0; }
        else { g[i] = 0; }
        ref[i] = this.refSteps;
        fired.push(i);
        this.totalSpikes++;
        if (collectSpikes && this.spikeAccum.length < 700) {
          this.spikeAccum.push(i);
        }
        for (let t = 0; t < tracked.length; t++) {
          const gk = tracked[t];
          if (this.groupMasks[gk][i]) this.counts[gk]++;
        }
      }
    }
    this.delayPtr = (this.delayPtr + 1) % this.delaySteps;
  }

  getRatesHz(winSec) {
    const out = {};
    for (const k of this.c.tracked) {
      const sz = (this.c.groups[k] && this.c.groups[k].length) || 0;
      out[k] = sz > 0 ? this.counts[k] / (sz * winSec) : 0;
    }
    out.pop_hz = this.c.nNeurons > 0 ? this.totalSpikes / (this.c.nNeurons * winSec) : 0;
    return out;
  }
}
