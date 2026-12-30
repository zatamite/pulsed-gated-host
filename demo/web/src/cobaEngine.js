// cobaEngine.js — Real Exponential-Euler COBA + CUBA-exact Engine (COBASUB1, v7.0)
// Matches v2/engine/coba_sim.py equations with ZERO backprop, ZERO per-edge edits,
// ZERO DC subtraction, and exact post-delay causal silence_idx masking.

export class COBASubConnectome {
  static fromArrayBuffer(buf) {
    const u8 = new Uint8Array(buf);
    const magic = String.fromCharCode(...u8.subarray(0, 8));
    if (magic !== 'COBASUB1') {
      throw new Error(`Invalid COBA sub-connectome magic: ${magic}`);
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

    const c = new COBASubConnectome();
    c.meta = meta;
    c.nNeurons = meta.n_neurons;
    c.nEdges = meta.n_edges;
    c.groups = {};
    for (const [k, arr] of Object.entries(meta.groups || {})) {
      c.groups[k] = Uint16Array.from(arr);
    }
    c.eye = {};
    for (const [k, pack] of Object.entries(meta.eye || {})) {
      c.eye[k] = {
        idx: Uint16Array.from(pack.idx),
        u: Float32Array.from(pack.u),
        v: Float32Array.from(pack.v),
      };
    }
    c.epgThetaDeg = Float32Array.from(meta.epg_theta_deg || []);
    c.fc2ThetaDeg = Float32Array.from(meta.fc2_theta_deg || []);

    c.subToFull = readArr(Int32Array, c.nNeurons);
    c.preIndptr = readArr(Uint32Array, c.nNeurons + 1);
    c.stPost = readArr(Uint16Array, c.nEdges);
    c.stCnt = readArr(Int16Array, c.nEdges);
    c.pos3d = readArr(Float32Array, c.nNeurons * 3);
    c.roleTag = readArr(Uint8Array, c.nNeurons);
    c.isGraded = readArr(Uint8Array, c.nNeurons);
    return c;
  }
}

class Rng32 {
  constructor(seed = 70) { this.s = seed >>> 0; }
  u01() {
    let t = (this.s += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gauss() {
    const u1 = Math.max(1e-7, this.u01());
    const u2 = this.u01();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }
}

export class LaminaOFFFast {
  constructor(n, frameMs) {
    this.prev = new Float32Array(n);
    this.tr = new Float32Array(n);
    this.a = Math.exp(-frameMs / 30.0);
  }
  reset() { this.prev.fill(0); this.tr.fill(0); }
  step(dark, out) {
    for (let i = 0; i < dark.length; i++) {
      const d = dark[i];
      const delta = d - this.prev[i];
      this.prev[i] = d;
      this.tr[i] = Math.max(0.0, this.tr[i] * this.a + (delta > 0.0 ? delta : 0.0));
      out[i] = Math.min(1.5, 0.25 * d + 0.75 * this.tr[i]);
    }
  }
}

export class LaminaOFFSlow {
  constructor(n, frameMs) {
    this.y = new Float32Array(n);
    this.a = Math.exp(-frameMs / 45.0);
  }
  reset() { this.y.fill(0); }
  step(dark, out) {
    for (let i = 0; i < dark.length; i++) {
      this.y[i] = this.y[i] * this.a + dark[i] * (1.0 - this.a);
      out[i] = this.y[i];
    }
  }
}

export class COBABrowserBrain {
  constructor(conn, seed = 70) {
    this.c = conn;
    const m = conn.meta;
    this.mode = 'coba'; // 'coba' | 'cuba_exact'
    this.dt = 0.1;
    this.vRest = -52.0;
    this.vReset = -52.0;
    this.vThresh = -45.0;
    this.tauM = 20.0;
    this.tauMGraded = m.tau_m_graded_ms || 3.0;
    this.tauE = 5.0;
    this.tauI = 5.0;
    this.Ee = 0.0;
    this.Ei = -70.0;
    this.gUnitE = m.g_unit_e || 0.0053;
    this.gUnitI = m.g_unit_i || 0.0080;
    this.gradedGainHz = m.graded_gain_hz || 1000.0;
    this.gradedExtG = m.graded_ext_g || 20.0;
    this.noiseStdMv = m.graded_noise_mv_std || 0.35;
    this.wSyn = m.w_syn || 0.275;
    this.poiWeight = this.wSyn * (m.f_poi || 250.0);
    this.refSteps = 22;
    this.delaySteps = 18;

    this.aM = Math.exp(-this.dt / this.tauM);
    this.aE = Math.exp(-this.dt / this.tauE);
    this.aI = Math.exp(-this.dt / this.tauI);
    this.cGs = (this.tauE / (this.tauM - this.tauE)) * (this.aM - this.aE);

    const N = conn.nNeurons;
    this.v = new Float32Array(N).fill(this.vRest);
    this.gE = new Float32Array(N);
    this.gI = new Float32Array(N);
    this.gC = new Float32Array(N); // CUBA-exact single conductance
    this.ref = new Int16Array(N);
    this.extMv = new Float32Array(N);
    this.extActive = new Uint8Array(N);
    this.silenced = new Uint8Array(N);

    // Compact graded cell list for fast analog delay buffer
    const grList = [];
    for (let i = 0; i < N; i++) if (conn.isGraded[i]) grList.push(i);
    this.grIdx = Uint16Array.from(grList);
    this.grDelay = Array.from({ length: this.delaySteps }, () => new Float32Array(this.grIdx.length));
    this.delaySpk = Array.from({ length: this.delaySteps }, () => []);
    this.delayPtr = 0;
    this.rng = new Rng32(seed);
    this.lastSpikes = [];

    this.tracked = [
      't5a_l', 't5a_r', 't5b_l', 't5b_r', 'hs_l', 'hs_r', 'dnp15_l', 'dnp15_r',
      'an', 'sa', 'mdn', 'dna01', 'dna02_l', 'dna02_r', 'dna03', 'odn1', 'dnp09', 'adn', 't1_flex',
      'lplc2', 'lc4', 'gf', 'mn9', 'pfl3_l', 'pfl3_r',
    ];
    this.groupMasks = {};
    this.counts = {};
    for (const k of this.tracked) {
      const mask = new Uint8Array(N);
      const arr = conn.groups[k] || [];
      for (let i = 0; i < arr.length; i++) mask[arr[i]] = 1;
      this.groupMasks[k] = mask;
      this.counts[k] = 0;
    }
    this.totalSpikes = 0;
  }

  setMode(mode) {
    if (mode !== 'coba' && mode !== 'cuba_exact') return;
    if (this.mode !== mode) {
      this.mode = mode;
      this.reset();
    }
  }

  setSilencing(silenceAN, silenceSA) {
    this.silenced.fill(0);
    if (silenceAN) {
      const a = this.c.groups.an || [];
      for (let i = 0; i < a.length; i++) this.silenced[a[i]] = 1;
    }
    if (silenceSA) {
      const s = this.c.groups.sa || [];
      for (let i = 0; i < s.length; i++) this.silenced[s[i]] = 1;
    }
  }

  reset(seed = null) {
    if (seed !== null) this.rng = new Rng32(seed);
    this.v.fill(this.vRest);
    this.gE.fill(0);
    this.gI.fill(0);
    this.gC.fill(0);
    this.ref.fill(0);
    this.extMv.fill(0);
    this.extActive.fill(0);
    for (let d = 0; d < this.delaySteps; d++) {
      this.delaySpk[d] = [];
      this.grDelay[d].fill(0);
    }
    this.delayPtr = 0;
    this.resetCounts();
  }

  resetCounts() {
    for (const k of this.tracked) this.counts[k] = 0;
    this.totalSpikes = 0;
  }

  setGradedDrive(idxArr, valsArr, scaleMv) {
    for (let i = 0; i < idxArr.length; i++) {
      const nid = idxArr[i];
      this.extMv[nid] = valsArr[i] * scaleMv;
      this.extActive[nid] = 1;
    }
  }

  clearGradedDrive() {
    this.extMv.fill(0);
    this.extActive.fill(0);
  }

  step(poiIdx, poiRate, poiLen) {
    const c = this.c;
    const N = c.nNeurons;
    const ptr = this.delayPtr;
    const indptr = c.preIndptr;
    const stPost = c.stPost;
    const stCnt = c.stCnt;
    const isCoba = this.mode === 'coba';
    const dSpk = this.delaySpk[ptr];
    const dGr = this.grDelay[ptr];

    // 1. Deliver delayed spikes (respecting causal post-delay silence_idx!)
    if (isCoba) {
      for (let s = 0; s < dSpk.length; s++) {
        const pre = dSpk[s];
        if (this.silenced[pre]) continue;
        const p0 = indptr[pre], p1 = indptr[pre + 1];
        for (let e = p0; e < p1; e++) {
          const post = stPost[e];
          const w = stCnt[e];
          if (w > 0) this.gE[post] += w * this.gUnitE;
          else if (w < 0) this.gI[post] += (-w) * this.gUnitI;
        }
      }
      // 2. Deliver delayed graded analog release from non-spiking L2/L3 cells
      for (let gi = 0; gi < this.grIdx.length; gi++) {
        const rel = dGr[gi];
        if (rel <= 1e-6) continue;
        const pre = this.grIdx[gi];
        if (this.silenced[pre]) continue;
        const p0 = indptr[pre], p1 = indptr[pre + 1];
        for (let e = p0; e < p1; e++) {
          const post = stPost[e];
          const w = stCnt[e];
          if (w > 0) this.gE[post] += w * rel * this.gUnitE;
          else if (w < 0) this.gI[post] += (-w) * rel * this.gUnitI;
        }
      }
    } else {
      // CUBA-exact parity (single signed conductance g, post-spike reset g=0)
      for (let s = 0; s < dSpk.length; s++) {
        const pre = dSpk[s];
        if (this.silenced[pre]) continue;
        const p0 = indptr[pre], p1 = indptr[pre + 1];
        for (let e = p0; e < p1; e++) {
          this.gC[stPost[e]] += stCnt[e] * this.wSyn;
        }
      }
      // Convert graded lamina analog release into equivalent Poisson spikes under CUBA-exact mode
      for (let gi = 0; gi < this.grIdx.length; gi++) {
        const rel = dGr[gi];
        if (rel <= 1e-6 || this.rng.u01() >= rel) continue;
        const pre = this.grIdx[gi];
        if (this.silenced[pre]) continue;
        const p0 = indptr[pre], p1 = indptr[pre + 1];
        for (let e = p0; e < p1; e++) {
          this.gC[stPost[e]] += stCnt[e] * this.wSyn;
        }
      }
    }

    // 3. Membrane update
    if (isCoba) {
      const dtOverTauM = this.dt / this.tauM;
      const dtOverTauGr = this.dt / this.tauMGraded;
      for (let i = 0; i < N; i++) {
        const gr = c.isGraded[i] === 1;
        if (!gr && this.ref[i] > 0) {
          this.ref[i]--;
          continue;
        }
        const ge = this.gE[i];
        const gi = this.gI[i];
        let gTot = 1.0 + ge + gi;
        let num = this.vRest + ge * this.Ee + gi * this.Ei;
        if (gr && this.extActive[i]) {
          const mv = this.extMv[i] + this.rng.gauss() * this.noiseStdMv;
          gTot += this.gradedExtG;
          num += (this.vRest + mv) * this.gradedExtG;
        }
        const vInf = num / gTot;
        const decay = Math.exp(-(gr ? dtOverTauGr : dtOverTauM) * gTot);
        this.v[i] = vInf + (this.v[i] - vInf) * decay;
        this.gE[i] = ge * this.aE;
        this.gI[i] = gi * this.aI;
      }
    } else {
      for (let i = 0; i < N; i++) {
        const gr = c.isGraded[i] === 1;
        if (!gr && this.ref[i] > 0) {
          this.ref[i]--;
          continue;
        }
        if (gr && this.extActive[i]) {
          this.v[i] = this.vRest + this.extMv[i] + this.rng.gauss() * this.noiseStdMv;
          this.gC[i] = 0;
        } else {
          const g = this.gC[i];
          this.v[i] = this.vRest + (this.v[i] - this.vRest) * this.aM + g * this.cGs;
          this.gC[i] = g * this.aE;
        }
      }
    }

    // 4. External Poisson inputs directly to v (Shiu target_var='v')
    const dtSec = this.dt * 1e-3;
    for (let k = 0; k < poiLen; k++) {
      const nid = poiIdx[k];
      if (this.rng.u01() < poiRate[k] * dtSec) {
        this.v[nid] += this.poiWeight;
      }
    }

    // 5. Spike detection (graded cells never spike or reset!)
    const newSpk = [];
    for (let i = 0; i < N; i++) {
      if (c.isGraded[i]) continue;
      if (this.ref[i] <= 0 && this.v[i] > this.vThresh) {
        this.v[i] = this.vReset;
        if (isCoba) { this.gE[i] = 0; this.gI[i] = 0; }
        else { this.gC[i] = 0; }
        this.ref[i] = this.refSteps;
        newSpk.push(i);
        this.totalSpikes++;
        for (let t = 0; t < this.tracked.length; t++) {
          const tk = this.tracked[t];
          if (this.groupMasks[tk][i]) this.counts[tk]++;
        }
      }
    }

    // 6. Update graded release delay slot
    const scaleRel = this.gradedGainHz * dtSec;
    const invSpan = 1.0 / (this.vThresh - this.vRest);
    for (let gi = 0; gi < this.grIdx.length; gi++) {
      const nid = this.grIdx[gi];
      const norm = Math.max(0.0, Math.min(2.0, (this.v[nid] - this.vRest) * invSpan));
      dGr[gi] = norm * scaleRel;
    }

    this.delaySpk[ptr] = newSpk;
    this.lastSpikes = newSpk;
    this.delayPtr = (ptr + 1) % this.delaySteps;
    return newSpk;
  }
}
