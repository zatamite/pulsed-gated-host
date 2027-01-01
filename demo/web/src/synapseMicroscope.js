// synapseMicroscope.js — Zoomable Two-Photon Mushroom Body Synapse Microscope
// Driven by real local 3-factor KC -> MBON STDP (gamma short-term + alpha/beta long-term).
// Structural dendritic spine / filopodia ("tiny hair") geometry is procedurally grown
// and accelerated from live Δw so users can visually watch learning rewire the brain.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const N_PER_LOBE = 24; // 24 gamma (ST) + 24 alpha/beta (LT) = 48 live synapses per fly
const TOTAL_SYN = N_PER_LOBE * 2;

function makeFlyMemoryState(seed = 1) {
  let s = seed >>> 0;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const syn = [];
  for (let i = 0; i < TOTAL_SYN; i++) {
    const isLongTerm = i >= N_PER_LOBE;
    const localIdx = i % N_PER_LOBE;
    const isApproach = localIdx < N_PER_LOBE / 2;
    const w0 = 0.45 + rnd() * 0.20;
    syn.push({
      isLongTerm,
      isApproach,
      // KC tuning: half prefer peach/food odor, half prefer social/danger odor
      kcType: (localIdx % 2 === 0) ? 'peach' : 'threat',
      w: w0,
      w0,
      elig: 0.0,
      cons: 0.0,   // structural consolidation (drives secondary forked "tiny hairs"!)
      jitter: (rnd() - 0.5) * 0.16,
      phase: rnd() * Math.PI * 2,
      flash: 0.0,
    });
  }
  return {
    syn,
    pamWave: 0.0,
    ppl1Wave: 0.0,
    manualPam: 0.0,
    manualPpl1: 0.0,
    totalMeals: 0,
    totalShocks: 0,
  };
}

export class SynapseMicroscope {
  constructor(dom) {
    this.dom = dom; // { win, canvas, btnClose, btnMale, btnFemale, btnPam, btnPpl1, camBtns, stDelta, ltDelta, countTxt, waveTxt, zoomLbl }
    this.open = false;
    this.activeSex = 'male';
    this.mem = {
      male: makeFlyMemoryState(101),
      female: makeFlyMemoryState(202),
    };
    this.t = 0;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.spineMeshes = [];
    this.kcFibers = [];
    this.daParticles = null;
    this.daVel = [];
    this.zoomTarget = null;
    this.zoomPos = null;
    this.inited = false;
    this._wireControls();
  }

  _wireControls() {
    const d = this.dom;
    if (d.btnClose) d.btnClose.addEventListener('click', () => this.setOpen(false));
    if (d.btnMale) d.btnMale.addEventListener('click', () => this.setSex('male'));
    if (d.btnFemale) d.btnFemale.addEventListener('click', () => this.setSex('female'));
    if (d.btnPam) d.btnPam.addEventListener('click', () => {
      const st = this.mem[this.activeSex];
      st.manualPam = 2.6;
      st.totalMeals++;
    });
    if (d.btnPpl1) d.btnPpl1.addEventListener('click', () => {
      const st = this.mem[this.activeSex];
      st.manualPpl1 = 2.6;
      st.totalShocks++;
    });
    if (d.camBtns) {
      d.camBtns.forEach((b) => {
        b.addEventListener('click', () => {
          d.camBtns.forEach((x) => x.classList.remove('active'));
          b.classList.add('active');
          this.setZoomPreset(b.dataset.zoom);
        });
      });
    }
  }

  setSex(sex) {
    this.activeSex = sex === 'female' ? 'female' : 'male';
    if (this.dom.btnMale) this.dom.btnMale.classList.toggle('active', this.activeSex === 'male');
    if (this.dom.btnFemale) this.dom.btnFemale.classList.toggle('active', this.activeSex === 'female');
  }

  setOpen(flag) {
    this.open = Boolean(flag);
    if (this.dom.win) this.dom.win.classList.toggle('hidden', !this.open);
    if (this.open) {
      if (!this.inited) this._initThree();
      this.resize();
    }
  }

  toggle() {
    this.setOpen(!this.open);
  }

  setZoomPreset(name) {
    if (!this.camera || !this.controls) return;
    if (name === 'lobe') {
      this.zoomPos = new THREE.Vector3(0, 3.0, 8.8);
      this.zoomTarget = new THREE.Vector3(0, 0.25, 0);
      if (this.dom.zoomLbl) this.dom.zoomLbl.textContent = 'FOV ~100 µm • Mushroom Body Lobes';
    } else if (name === 'zone') {
      this.zoomPos = new THREE.Vector3(-2.0, 1.35, 3.8);
      this.zoomTarget = new THREE.Vector3(-2.0, 0.25, 0);
      if (this.dom.zoomLbl) this.dom.zoomLbl.textContent = 'FOV ~25 µm • γ1–γ5 Compartment';
    } else if (name === 'spine') {
      // Tight close-up directly onto a sprouting spine + secondary hair kissing a KC axonal bouton!
      this.zoomPos = new THREE.Vector3(-2.15, 0.68, 1.55);
      this.zoomTarget = new THREE.Vector3(-2.15, 0.42, 0.0);
      if (this.dom.zoomLbl) this.dom.zoomLbl.textContent = 'FOV ~2 µm • Single KC→MBON Spine & Filopodia';
    }
  }

  _initThree() {
    this.inited = true;
    const cv = this.dom.canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x040912);
    this.scene.fog = new THREE.FogExp2(0x040912, 0.065);

    this.camera = new THREE.PerspectiveCamera(40, 1.8, 0.08, 60);
    this.camera.position.set(0, 3.0, 8.8);

    this.controls = new OrbitControls(this.camera, cv);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.65;
    this.controls.maxDistance = 16.0;
    this.controls.target.set(0, 0.25, 0);
    this.controls.addEventListener('start', () => {
      // Cancel preset glide when user manually drags/zooms
      this.zoomPos = null;
      this.zoomTarget = null;
    });

    // Bioluminescent microscopy lights
    this.scene.add(new THREE.AmbientLight(0x88a8d8, 0.65));
    const key = new THREE.DirectionalLight(0xe0f2fe, 1.6);
    key.position.set(4, 6, 5);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xa78bfa, 0.85);
    rim.position.set(-4, 2, -4);
    this.scene.add(rim);

    // Subtle micrometer grid plane below dendrites
    const grid = new THREE.GridHelper(16, 20, 0x1e3a5f, 0x0c1b2e);
    grid.position.y = -1.2;
    this.scene.add(grid);

    // Two parallel MBON dendritic trunks:
    //   Left  (x = -2.2): γ Lobe (Short-Term Memory, fast actin remodeling)
    //   Right (x = +2.2): α/β Lobe (Long-Term Memory, consolidated forked micro-hairs)
    const makeTrunk = (xCenter, colorHex, emissiveHex) => {
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(xCenter, -0.35, -3.2),
        new THREE.Vector3(xCenter + 0.14, -0.25, -1.0),
        new THREE.Vector3(xCenter - 0.12, -0.22, 1.0),
        new THREE.Vector3(xCenter, -0.30, 3.2),
      ]);
      const geo = new THREE.TubeGeometry(curve, 36, 0.16, 14, false);
      const mat = new THREE.MeshStandardMaterial({
        color: colorHex, emissive: emissiveHex, emissiveIntensity: 0.35,
        roughness: 0.32, metalness: 0.08,
      });
      const mesh = new THREE.Mesh(geo, mat);
      this.scene.add(mesh);
      return curve;
    };

    const gCurve = makeTrunk(-2.2, 0x2dd4bf, 0x0f766e); // γ Short-Term trunk (teal)
    const abCurve = makeTrunk(2.2, 0xa78bfa, 0x5b21b6); // α/β Long-Term trunk (violet)

    // Crossing Kenyon Cell (KC) parallel axonal fibers + synaptic boutons overhead
    const kcMatBase = new THREE.MeshStandardMaterial({
      color: 0x67e8f9, emissive: 0x0891b2, emissiveIntensity: 0.28,
      transparent: true, opacity: 0.62, roughness: 0.3,
    });
    for (let i = 0; i < N_PER_LOBE; i++) {
      const frac = (i + 0.5) / N_PER_LOBE;
      const z = -2.85 + frac * 5.7;
      const yFiber = 0.78 + ((i % 3) - 1) * 0.12;
      const fGeo = new THREE.CylinderGeometry(0.022, 0.022, 7.6, 8);
      fGeo.rotateZ(Math.PI / 2);
      const fiber = new THREE.Mesh(fGeo, kcMatBase.clone());
      fiber.position.set(0, yFiber, z);
      this.scene.add(fiber);
      this.kcFibers.push(fiber);
    }

    // Build 48 dynamic dendritic spines + secondary forked "tiny hair" filopodia!
    const shaftGeo = new THREE.CylinderGeometry(0.016, 0.032, 1.0, 8);
    shaftGeo.translate(0, 0.5, 0);
    const headGeo = new THREE.SphereGeometry(0.072, 12, 10);
    const hairGeo = new THREE.CylinderGeometry(0.006, 0.016, 0.42, 6);
    hairGeo.translate(0, 0.21, 0);

    for (let i = 0; i < TOTAL_SYN; i++) {
      const isLT = i >= N_PER_LOBE;
      const li = i % N_PER_LOBE;
      const frac = (li + 0.5) / N_PER_LOBE;
      const curve = isLT ? abCurve : gCurve;
      const basePos = curve.getPoint(0.08 + frac * 0.84);
      const isApproach = li < N_PER_LOBE / 2;

      const root = new THREE.Group();
      root.position.copy(basePos);
      // Slight radial spread around trunk so hairs read organically in 3D
      const side = ((li % 2) === 0 ? 1 : -1) * 0.22;
      root.rotation.z = side;
      root.rotation.x = ((li % 3) - 1) * 0.12;

      const mat = new THREE.MeshStandardMaterial({
        color: isApproach ? 0x4ade80 : 0xfb7185,
        emissive: isApproach ? 0x166534 : 0x881337,
        emissiveIntensity: 0.45,
        roughness: 0.25,
      });

      const shaft = new THREE.Mesh(shaftGeo, mat);
      root.add(shaft);

      const head = new THREE.Mesh(headGeo, mat);
      head.position.y = 0.92;
      root.add(head);

      // Two tiny secondary forked micro-hairs (filopodia) that sprout when learning consolidates!
      const hairA = new THREE.Mesh(hairGeo, mat);
      hairA.position.y = 0.48;
      hairA.rotation.z = 0.72;
      hairA.rotation.x = 0.25;
      root.add(hairA);

      const hairB = new THREE.Mesh(hairGeo, mat);
      hairB.position.y = 0.62;
      hairB.rotation.z = -0.68;
      hairB.rotation.x = -0.32;
      root.add(hairB);

      // Matching presynaptic axonal bouton swelling on KC fiber directly overhead
      const bouton = new THREE.Mesh(
        new THREE.SphereGeometry(0.052, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 })
      );
      bouton.position.set(basePos.x, 0.78 + ((li % 3) - 1) * 0.12, basePos.z);
      this.scene.add(bouton);

      this.scene.add(root);
      this.spineMeshes.push({ root, shaft, head, hairA, hairB, mat, bouton, isLT, isApproach });
    }

    // Drifting Dopamine Wave particles (PAM gold / PPL1 crimson)
    const nDA = 120;
    const daPos = new Float32Array(nDA * 3);
    const daCol = new Float32Array(nDA * 3);
    for (let i = 0; i < nDA; i++) {
      daPos[i * 3] = (Math.random() - 0.5) * 8.0;
      daPos[i * 3 + 1] = -0.6 + Math.random() * 2.4;
      daPos[i * 3 + 2] = (Math.random() - 0.5) * 6.5;
      daCol[i * 3] = 0.98; daCol[i * 3 + 1] = 0.78; daCol[i * 3 + 2] = 0.2;
      this.daVel.push((Math.random() - 0.5) * 0.8 + 0.5);
    }
    const daGeo = new THREE.BufferGeometry();
    daGeo.setAttribute('position', new THREE.BufferAttribute(daPos, 3));
    daGeo.setAttribute('color', new THREE.BufferAttribute(daCol, 3));
    this.daParticles = new THREE.Points(
      daGeo,
      new THREE.PointsMaterial({
        size: 0.11, vertexColors: true, transparent: true, opacity: 0.0,
        blending: THREE.AdditiveBlending, depthWrite: false,
      })
    );
    this.scene.add(this.daParticles);
    this.resize();
  }

  resize() {
    if (!this.renderer || !this.dom.canvas) return;
    const cv = this.dom.canvas;
    const w = cv.clientWidth || 560;
    const h = cv.clientHeight || 310;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // Real local 3-factor KC -> MBON STDP update (runs EVERY frame for BOTH flies!)
  _stepMemory(st, dt, ev) {
    const pam = Math.min(2.6, (ev.pam || 0) + st.manualPam);
    const ppl1 = Math.min(2.6, (ev.ppl1 || 0) + st.manualPpl1);
    st.manualPam = Math.max(0, st.manualPam - dt * 0.52);
    st.manualPpl1 = Math.max(0, st.manualPpl1 - dt * 0.52);
    st.pamWave = Math.max(st.pamWave * Math.exp(-dt * 0.65), pam * 0.65);
    st.ppl1Wave = Math.max(st.ppl1Wave * Math.exp(-dt * 0.65), ppl1 * 0.65);

    const kcPeach = Math.min(1.0, ev.kcPeach || (st.manualPam > 0.1 ? 0.95 : 0.10));
    const kcThreat = Math.min(1.0, ev.kcThreat || (st.manualPpl1 > 0.1 ? 0.95 : 0.08));

    for (let i = 0; i < st.syn.length; i++) {
      const s = st.syn[i];
      const pre = s.kcType === 'peach' ? kcPeach : kcThreat;
      // Eligibility trace (fast coincidence window)
      s.elig = s.elig * Math.exp(-dt * 0.8) + pre * dt * 2.2;
      s.elig = Math.min(1.4, s.elig);

      // Two-speed compartment dynamics:
      //   γ (ST): fast plastic learning + faster passive decay
      //   α/β (LT): slower learning rate + strong persistence / spine consolidation
      const eta = s.isLongTerm ? 0.24 : 0.68;
      const decay = s.isLongTerm ? 0.005 : 0.032;

      // Signed 3-factor rule matching Drosophila MB valence wiring:
      //   PAM reward strengthens Approach hairs & prunes Avoid hairs
      //   PPL1 punishment strengthens Avoid hairs & prunes Approach hairs
      const daNet = s.isApproach ? (pam - ppl1) : (ppl1 - pam);
      const dw = eta * s.elig * daNet * dt;
      s.w = Math.max(0.08, Math.min(1.35, s.w + dw - decay * (s.w - s.w0) * dt));

      // Structural consolidation builds secondary forked "tiny hairs" when w stays elevated
      const targetCons = Math.max(0, Math.min(1.0, (s.w - 0.52) * 1.65));
      const cRate = s.isLongTerm ? 0.35 : 0.85;
      s.cons += (targetCons - s.cons) * Math.min(1, dt * cRate);
      s.flash = Math.max(s.flash * Math.exp(-dt * 2.5), Math.abs(dw) * 14.0);
    }
  }

  step(dt, maleEv, femaleEv) {
    this.t += dt;
    this._stepMemory(this.mem.male, dt, maleEv);
    this._stepMemory(this.mem.female, dt, femaleEv);

    if (!this.open || !this.inited) return;

    const st = this.mem[this.activeSex];
    let gSum = 0, abSum = 0, grown = 0, pruned = 0;

    for (let i = 0; i < TOTAL_SYN; i++) {
      const s = st.syn[i];
      const v = this.spineMeshes[i];
      const dw = s.w - s.w0;
      if (s.isLongTerm) abSum += dw;
      else gSum += dw;
      if (s.w >= 0.68) grown++;
      if (s.w <= 0.36) pruned++;

      // Subtle living actin breathing motion
      const breathe = 0.03 * Math.sin(this.t * 2.4 + s.phase);
      const len = Math.max(0.14, 0.25 + s.w * 0.72 + breathe);
      const thick = 0.55 + s.w * 0.85;

      v.shaft.scale.set(thick, len, thick);
      v.head.position.y = len * 0.94;
      v.head.scale.setScalar(0.50 + s.w * 0.95);

      // Forked secondary "tiny hairs" (filopodia) grow out as synapse consolidates!
      const fScale = Math.max(0.01, s.cons * (s.isLongTerm ? 1.25 : 0.85));
      v.hairA.scale.set(fScale, fScale, fScale);
      v.hairA.visible = fScale > 0.06;
      v.hairB.scale.set(fScale * 0.9, fScale * 0.9, fScale * 0.9);
      v.hairB.visible = fScale > 0.08;

      // Dynamic glow when dopamine wave hits active KC->MBON synapse
      v.mat.emissiveIntensity = 0.35 + s.w * 0.45 + s.flash * 1.4;
      if (s.flash > 0.15) {
        v.mat.color.setHex(s.isApproach ? 0xfde047 : 0xfda4af);
      } else {
        v.mat.color.setHex(s.isApproach ? 0x4ade80 : 0xfb7185);
      }

      // Bouton brightens when spine physically contacts crossing KC fiber
      v.bouton.material.opacity = Math.min(1.0, 0.25 + s.w * 0.7);
      v.bouton.scale.setScalar(0.75 + s.w * 0.55);
    }

    // Highlight active KC axonal fibers subtly
    for (let i = 0; i < this.kcFibers.length; i++) {
      const f = this.kcFibers[i];
      const isPeachFiber = (i % 2 === 0);
      const act = isPeachFiber ? (st.pamWave > 0.1 ? 0.9 : 0.3) : (st.ppl1Wave > 0.1 ? 0.9 : 0.25);
      f.material.emissiveIntensity = 0.18 + act * 0.55;
    }

    // Dopamine wave particles (PAM = golden wave, PPL1 = crimson wave)
    const maxWave = Math.max(st.pamWave, st.ppl1Wave);
    if (this.daParticles) {
      const posArr = this.daParticles.geometry.attributes.position.array;
      const colArr = this.daParticles.geometry.attributes.color.array;
      const isReward = st.pamWave >= st.ppl1Wave;
      for (let i = 0; i < this.daVel.length; i++) {
        posArr[i * 3] += this.daVel[i] * dt * (1.0 + maxWave * 2.5);
        if (posArr[i * 3] > 4.2) posArr[i * 3] = -4.2;
        if (isReward) {
          colArr[i * 3] = 0.99; colArr[i * 3 + 1] = 0.80; colArr[i * 3 + 2] = 0.22; // PAM gold
        } else {
          colArr[i * 3] = 0.99; colArr[i * 3 + 1] = 0.30; colArr[i * 3 + 2] = 0.42; // PPL1 crimson
        }
      }
      this.daParticles.geometry.attributes.position.needsUpdate = true;
      this.daParticles.geometry.attributes.color.needsUpdate = true;
      this.daParticles.material.opacity = Math.min(0.85, maxWave * 0.72);
    }

    // Smooth preset zoom glide
    if (this.zoomPos && this.zoomTarget) {
      this.camera.position.lerp(this.zoomPos, dt * 4.5);
      this.controls.target.lerp(this.zoomTarget, dt * 4.5);
      if (this.camera.position.distanceTo(this.zoomPos) < 0.03) {
        this.zoomPos = null;
        this.zoomTarget = null;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    // Update numeric readouts
    if (this.dom.stDelta) this.dom.stDelta.textContent = `${gSum >= 0 ? '+' : ''}${(gSum / N_PER_LOBE).toFixed(3)}`;
    if (this.dom.ltDelta) this.dom.ltDelta.textContent = `${abSum >= 0 ? '+' : ''}${(abSum / N_PER_LOBE).toFixed(3)}`;
    if (this.dom.countTxt) this.dom.countTxt.textContent = `${grown} grown / ${pruned} pruned`;
    if (this.dom.waveTxt) {
      this.dom.waveTxt.textContent = st.pamWave > 0.15
        ? 'PAM Dopamine Wave (Reward)'
        : st.ppl1Wave > 0.15
          ? 'PPL1 Dopamine Wave (Punishment)'
          : 'Quiet baseline — watching actin micro-hairs';
      this.dom.waveTxt.style.color = st.pamWave > 0.15 ? '#fde047' : st.ppl1Wave > 0.15 ? '#fda4af' : '#94a3b8';
    }
  }
}
