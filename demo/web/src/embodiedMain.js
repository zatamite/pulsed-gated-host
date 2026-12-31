import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const $ = (id) => document.getElementById(id);
const LEGS = ['T1L', 'T1R', 'T2L', 'T2R', 'T3L', 'T3R'];
const GLB_LEGS = ['lf', 'rf', 'lm', 'rm', 'lh', 'rh'];
const SIM_SCALE = 10.0; // 1 MuJoCo sim unit == 10.0 mm -> display in mm (1 unit = 1 mm)

let data = null;
let currentClipKey = 'walk_intact';
let currentCamPreset = 'iso';
let rigMode = 'realistic'; // 'realistic' (NeuroMechFly PBR male) | 'mujoco' (exact 1:1 capsule rig)
let playing = true;
let looping = true;
let speed = 0.5;
let frameFloat = 0;
let lastTs = performance.now();

// Three.js objects
let renderer, scene, camera, controls, mjWorld;
let flyRoot, eyeLSite, tarsSites = {}, contactRings = {}, trailLine, proxLine, loomDisc, cloudSphere;
let legPivots = [];
let mnCells = [];

// Realistic GLB objects
let realisticRoot = null;
let realisticJoints = {};
let realisticRestQuats = {};
let realisticEyeL = null;
let realisticTarsTips = {};
let glbLoaded = false;

// Exact similarity transform q_Rx(-90°) * q_mj * q_Rx(+90°) maps MuJoCo (+Z up, +X fwd, +Y left)
// directly into Three.js (+Y up, +X fwd, -Z left) with zero handedness/axis bugs!
const Q_MJ_TO_THREE = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
const Q_THREE_TO_MJ = Q_MJ_TO_THREE.clone().invert();
const Y_AXIS = new THREE.Vector3(0, 1, 0);
const _eTmp = new THREE.Euler();
const _qTmp = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _vTmp = new THREE.Vector3();

function makeCapsuleBetween(p0, p1, radius, mat) {
  const a = new THREE.Vector3(...p0);
  const b = new THREE.Vector3(...p1);
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(1e-4, dir.length());
  const geo = new THREE.CylinderGeometry(radius, radius * 0.85, len, 14);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  mesh.castShadow = true;
  return mesh;
}

function initMnGrid() {
  const grid = $('mn-grid');
  grid.innerHTML = '';
  mnCells = [];
  for (const leg of LEGS) {
    const row = document.createElement('div');
    row.className = 'mn-row';
    const lbl = document.createElement('span');
    lbl.textContent = leg;
    row.appendChild(lbl);
    for (let j = 0; j < 6; j++) {
      const c = document.createElement('div');
      c.className = 'mn-cell';
      c.textContent = '0';
      row.appendChild(c);
      mnCells.push(c);
    }
    grid.appendChild(row);
  }
}

function loadRealisticFlyGLB() {
  realisticRoot = new THREE.Group();
  realisticRoot.visible = (rigMode === 'realistic');
  scene.add(realisticRoot);

  new GLTFLoader().load(
    './assets/neuromechfly_rigged.glb',
    (gltf) => {
      const model = gltf.scene;
      // GLB's own world origin already centers the thorax around x=0, z=0; resting tarsus5 sits near y~0.0.
      model.position.set(0.0, -1.28, 0.0);
      model.scale.setScalar(1.08);

      model.traverse((obj) => {
        if (obj.name) {
          realisticJoints[obj.name] = obj;
          realisticRestQuats[obj.name] = obj.quaternion.clone();
        }
        if (obj.isMesh) {
          obj.castShadow = true;
          obj.receiveShadow = true;
          const nm = obj.name || '';
          if (nm.includes('_eye')) {
            obj.material = obj.material.clone();
            obj.material.color.setHex(0xb91c1c);
            obj.material.emissive.setHex(0x450a0a);
            obj.material.emissiveIntensity = 0.25;
            obj.material.roughness = 0.16;
            obj.material.metalness = 0.08;
            if ('clearcoat' in obj.material) obj.material.clearcoat = 0.85;
          } else if (nm.includes('abdomen5') || nm.includes('abdomen6')) {
            // Authentic Drosophila male posterior melanization (dark rounded A5-A6 band!)
            obj.material = obj.material.clone();
            obj.material.color.setHex(0x1b1410);
            obj.material.roughness = 0.36;
            obj.material.metalness = 0.12;
          } else if (nm.includes('abdomen')) {
            obj.material = obj.material.clone();
            obj.material.color.setHex(0x9a6b32);
            obj.material.roughness = 0.42;
          } else if (nm.includes('c_head') || nm.includes('c_thorax')) {
            obj.material = obj.material.clone();
            obj.material.color.setHex(0xa86f32);
            obj.material.roughness = 0.32;
            obj.material.metalness = 0.08;
          } else if (nm.includes('_wing')) {
            obj.material = obj.material.clone();
            obj.material.color.setHex(0xe0f2fe);
            obj.material.transparent = true;
            obj.material.opacity = 0.34;
            obj.material.depthWrite = false;
            obj.material.side = THREE.DoubleSide;
            if ('iridescence' in obj.material) obj.material.iridescence = 0.85;
          } else if (nm.includes('coxa') || nm.includes('femur') || nm.includes('tibia') || nm.includes('tarsus')) {
            obj.material = obj.material.clone();
            obj.material.color.setHex(0x7c4e24);
            obj.material.roughness = 0.44;
          }
        }
      });

      // Slight rounded male tip silhouette on A5-A6
      if (realisticJoints['c_abdomen5']) {
        realisticJoints['c_abdomen5'].scale.set(0.92, 0.96, 0.96);
      }
      if (realisticJoints['c_abdomen6']) {
        realisticJoints['c_abdomen6'].scale.set(0.88, 0.95, 0.95);
      }

      realisticEyeL = realisticJoints['l_eye'] || realisticJoints['c_head'] || null;
      LEGS.forEach((leg, li) => {
        const g = GLB_LEGS[li];
        realisticTarsTips[leg] = realisticJoints[`${g}_tarsus5`] || realisticJoints[`${g}_tarsus1`] || null;
      });

      realisticRoot.add(model);
      glbLoaded = true;
      updateRigVisibility();
      if (data) applyFrame(Math.floor(frameFloat));
    },
    undefined,
    (err) => {
      console.warn('NeuroMechFly GLB failed to load; falling back to MuJoCo Rig:', err);
      rigMode = 'mujoco';
      updateRigVisibility();
    }
  );
}

function updateRigVisibility() {
  const showReal = (rigMode === 'realistic' && glbLoaded);
  if (flyRoot) flyRoot.visible = (rigMode === 'mujoco');
  if (realisticRoot) realisticRoot.visible = showReal;
  const sub = $('rig-subtitle');
  if (sub) {
    sub.textContent = (rigMode === 'mujoco')
      ? '(Exact 1:1 MuJoCo V3.2b Capsules • Splay 45° • Bio-T1)'
      : showReal
        ? '(NeuroMechFly PBR + Male A5–A6 • Real 18-DoF Angles)'
        : '(Loading NeuroMechFly PBR + Male A5–A6...)';
  }
  document.querySelectorAll('#rig-row .seg').forEach((b) => {
    b.classList.toggle('active', b.dataset.rig === rigMode);
  });
}

function initThree(geom) {
  const wrap = $('fly-3d-wrap');
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  renderer.shadowMap.enabled = true;
  wrap.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(38, wrap.clientWidth / Math.max(1, wrap.clientHeight), 0.1, 100);
  camera.position.set(5.8, 3.0, 6.6);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0.3, 1.0, 0.0);
  controls.update();

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.72));
  const key = new THREE.DirectionalLight(0xfff7ed, 1.5);
  key.position.set(6, 12, 7);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.near = 1;
  key.shadow.camera.far = 30;
  key.shadow.camera.left = -8;
  key.shadow.camera.right = 8;
  key.shadow.camera.top = 8;
  key.shadow.camera.bottom = -8;
  scene.add(key);

  const rim = new THREE.DirectionalLight(0x38bdf8, 0.65);
  rim.position.set(-6, 5, -6);
  scene.add(rim);

  const fill = new THREE.DirectionalLight(0xfef3c7, 0.35);
  fill.position.set(0, -4, 6);
  scene.add(fill);

  // Floor in Three.js space (1 grid cell = 1 mm)
  const floorGeo = new THREE.PlaneGeometry(40, 40);
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x071320, roughness: 0.92, metalness: 0.08 });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(24, 24, 0x1e4e79, 0x0d263d);
  grid.position.y = 0.005;
  scene.add(grid);

  // Rotate exact MuJoCo (+Z up, +X fwd, +Y left) -> Three.js (+Y up, +X fwd, -Z left)
  mjWorld = new THREE.Group();
  mjWorld.rotation.x = -Math.PI / 2;
  scene.add(mjWorld);

  const S = SIM_SCALE;
  flyRoot = new THREE.Group();
  mjWorld.add(flyRoot);

  const matThorax = new THREE.MeshStandardMaterial({ color: 0xb97a35, roughness: 0.45, metalness: 0.15 });
  const matHead = new THREE.MeshStandardMaterial({ color: 0x8f2424, roughness: 0.35, metalness: 0.1 });
  const matEye = new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0x7f1d1d, emissiveIntensity: 0.65, roughness: 0.2 });
  const matAbd = new THREE.MeshStandardMaterial({ color: 0x6b4722, roughness: 0.55, metalness: 0.1 });
  const matWing = new THREE.MeshStandardMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.24, side: THREE.DoubleSide });
  const matFem = new THREE.MeshStandardMaterial({ color: 0xd99b4e, roughness: 0.45 });
  const matTib = new THREE.MeshStandardMaterial({ color: 0x9b6630, roughness: 0.5 });
  const matTars = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.6 });

  flyRoot.add(makeCapsuleBetween([-geom.thorax_half_len * S, 0, 0], [geom.thorax_half_len * S, 0, 0], geom.thorax_radius * S, matThorax));

  const head = new THREE.Mesh(new THREE.SphereGeometry(geom.head_radius * S, 20, 16), matHead);
  head.position.set(geom.head_pos[0] * S, geom.head_pos[1] * S, geom.head_pos[2] * S);
  head.castShadow = true;
  flyRoot.add(head);

  const eyeL = new THREE.Mesh(new THREE.SphereGeometry(0.016 * S, 16, 12), matEye);
  eyeL.position.set(geom.eye_L[0] * S, geom.eye_L[1] * S, geom.eye_L[2] * S);
  flyRoot.add(eyeL);
  eyeLSite = eyeL;

  const eyeR = new THREE.Mesh(new THREE.SphereGeometry(0.016 * S, 16, 12), matEye);
  eyeR.position.set(geom.eye_R[0] * S, geom.eye_R[1] * S, geom.eye_R[2] * S);
  flyRoot.add(eyeR);

  const abd = new THREE.Mesh(new THREE.SphereGeometry(1.0, 20, 16), matAbd);
  abd.position.set(geom.abdomen_pos[0] * S, geom.abdomen_pos[1] * S, geom.abdomen_pos[2] * S);
  abd.scale.set(geom.abdomen_radii[0] * S, geom.abdomen_radii[1] * S, geom.abdomen_radii[2] * S);
  abd.castShadow = true;
  flyRoot.add(abd);

  for (const sgn of [1, -1]) {
    const wing = new THREE.Mesh(new THREE.CircleGeometry(0.95, 20), matWing);
    wing.scale.set(1.25, 0.44, 1.0);
    wing.position.set(-1.15, sgn * 0.48, 0.48);
    wing.rotation.set(sgn * 0.14, 0.08, sgn * -0.25);
    flyRoot.add(wing);
  }

  legPivots = [];
  for (const lg of geom.legs) {
    const coxaBase = new THREE.Group();
    coxaBase.position.set(lg.coxa[0] * S, lg.coxa[1] * S, lg.coxa[2] * S);
    coxaBase.rotation.z = lg.yaw;
    flyRoot.add(coxaBase);

    const thcPivot = new THREE.Group();
    coxaBase.add(thcPivot);
    thcPivot.add(new THREE.Mesh(new THREE.SphereGeometry(0.012 * S, 10, 8), matFem));

    const ctrPivot = new THREE.Group();
    thcPivot.add(ctrPivot);
    const femEnd = [lg.fem[0] * S, lg.fem[1] * S, lg.fem[2] * S];
    ctrPivot.add(makeCapsuleBetween([0, 0, 0], femEnd, 0.011 * S, matFem));

    const ftiPivot = new THREE.Group();
    ftiPivot.position.set(femEnd[0], femEnd[1], femEnd[2]);
    ctrPivot.add(ftiPivot);
    const tibEnd = [lg.tib[0] * S, lg.tib[1] * S, lg.tib[2] * S];
    ftiPivot.add(makeCapsuleBetween([0, 0, 0], tibEnd, 0.008 * S, matTib));

    const tars = new THREE.Mesh(new THREE.SphereGeometry(geom.tarsus_radius * S, 12, 10), matTars.clone());
    tars.position.set(tibEnd[0], tibEnd[1], tibEnd[2]);
    tars.castShadow = true;
    ftiPivot.add(tars);
    tarsSites[lg.name] = tars;

    legPivots.push({ name: lg.name, side: lg.side, thcPivot, ctrPivot, ftiPivot, tarsMesh: tars });

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.11, 0.24, 20),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.0, side: THREE.DoubleSide })
    );
    ring.position.z = 0.015;
    mjWorld.add(ring);
    contactRings[lg.name] = ring;
  }

  // CoM trail ribbon
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(200 * 3), 3));
  trailGeo.setDrawRange(0, 0);
  trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.85 }));
  mjWorld.add(trailLine);

  // T1L -> Eye proximity vector line
  const proxGeo = new THREE.BufferGeometry();
  proxGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  proxLine = new THREE.Line(proxGeo, new THREE.LineBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.0 }));
  mjWorld.add(proxLine);

  // Visual Looming Disc (Escape mode only)
  loomDisc = new THREE.Mesh(
    new THREE.CircleGeometry(1.0, 32),
    new THREE.MeshBasicMaterial({ color: 0xfb7185, transparent: true, opacity: 0.0, side: THREE.DoubleSide })
  );
  loomDisc.position.set(2.8, 0.0, 1.75);
  loomDisc.rotation.y = Math.PI / 2;
  mjWorld.add(loomDisc);

  cloudSphere = new THREE.Mesh(
    new THREE.PlaneGeometry(14, 14),
    new THREE.MeshBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.0, side: THREE.DoubleSide })
  );
  cloudSphere.position.set(3.4, 0.0, 2.0);
  cloudSphere.rotation.y = Math.PI / 2;
  mjWorld.add(cloudSphere);

  // Load realistic NeuroMechFly v2 GLB (adapted w/ male A5-A6 melanization)
  loadRealisticFlyGLB();
  updateRigVisibility();

  const ro = new ResizeObserver(() => {
    const w = wrap.clientWidth;
    const h = Math.max(1, wrap.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
  ro.observe(wrap);
}

function setCameraPreset(preset) {
  currentCamPreset = preset;
  const clip = data?.clips?.[currentClipKey];
  const fi = Math.min(Math.floor(frameFloat), (clip?.n_frames || 1) - 1);
  const com = clip?.com_mm?.[fi] || [0, 0, 1.35];
  const tx = com[0], ty = com[2], tz = -com[1];
  if (preset === 'iso') {
    camera.position.set(tx + 5.8, ty + 3.0, tz + 6.6);
    controls.target.set(tx + 0.3, ty - 0.35, tz);
  } else if (preset === 'side') {
    camera.position.set(tx + 0.2, ty + 0.6, tz + 7.6);
    controls.target.set(tx + 0.2, ty - 0.25, tz);
  } else if (preset === 'top') {
    camera.position.set(tx + 0.01, ty + 7.8, tz + 0.01);
    controls.target.set(tx, ty - 0.5, tz);
  } else if (preset === 'eye') {
    camera.position.set(tx + 4.4, ty + 1.3, tz - 4.0);
    controls.target.set(tx + 0.9, ty - 0.35, tz - 0.2);
  }
  controls.update();
}

function drawCxCard(cx) {
  const sum = $('cx-summary');
  const cvs = $('cx-canvas');
  const ctx = cvs.getContext('2d');
  ctx.clearRect(0, 0, cvs.width, cvs.height);
  if (!cx || !cx.available) {
    sum.textContent = 'Run exp_v3_11_cx_dna02_rin_sweep.py to populate zero-DC CX PFL3 -> DNa02 goal-swap traces.';
    ctx.fillStyle = '#64748b';
    ctx.font = '10px Consolas, monospace';
    ctx.fillText('Awaiting exp_v3_11...', 16, 62);
    return;
  }
  sum.innerHTML = `<code>${cx.best_label}</code> (<code>α=${cx.alpha}, g_i=${cx.gi}</code>) • S1 <strong>${cx.raw_s1_mean}°</strong> (${cx.raw_s1_n_lt_45}/16) • S2 <strong>${cx.raw_s2_mean}°</strong> (${cx.raw_s2_n_lt_45}/16) • bias <code>${cx.bias_hz >= 0 ? '+' : ''}${cx.bias_hz} Hz</code> • <strong>${cx.verdict} (${cx.checks_passed})</strong>`;

  const w = cvs.width, h = cvs.height;
  const padL = 28, padR = 8, padT = 12, padB = 18;
  const pw = w - padL - padR, ph = h - padT - padB;
  const tr = cx.traces;
  const n = tr.t_ms.length;

  const xSwap = padL + (15 / Math.max(1, n - 1)) * pw;
  ctx.fillStyle = 'rgba(251, 191, 36, 0.08)';
  ctx.fillRect(xSwap, padT, padL + pw - xSwap, ph);
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(xSwap, padT); ctx.lineTo(xSwap, padT + ph); ctx.stroke();
  ctx.setLineDash([]);

  const y45 = padT + (1 - 45 / 180) * ph;
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.45)';
  ctx.beginPath(); ctx.moveTo(padL, y45); ctx.lineTo(padL + pw, y45); ctx.stroke();

  const series = [
    ['Open_Loop', '#64748b', 1.2],
    ['FC2_SHUF', '#a78bfa', 1.3],
    ['FC2_UNIFORM', '#fb7185', 1.3],
    ['Raw_DNa02', '#38bdf8', 2.2],
  ];
  for (const [key, col, lw] of series) {
    const arr = tr.mean_err_deg[key];
    if (!arr) continue;
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = padL + (i / Math.max(1, n - 1)) * pw;
      const y = padT + (1 - Math.min(180, Math.max(0, v)) / 180) * ph;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  ctx.fillStyle = '#94a3b8';
  ctx.font = '8.5px Consolas, monospace';
  ctx.fillText('180°', 2, padT + 6);
  ctx.fillText('45°', 6, y45 + 3);
  ctx.fillText('0°', 12, padT + ph);
  const isCB = (tr.design === 'counterbalanced_4x4_cardinal_swap');
  ctx.fillText(isCB ? 'S1 (4 goals)' : '0° goal', padL + 8, h - 4);
  ctx.fillText(isCB ? 'S2 (180° flip)' : '180° swap', xSwap + 8, h - 4);
  // Crisp inline 4-series legend
  ctx.font = '8px Consolas, monospace';
  const legend = [
    ['Raw', '#38bdf8'],
    ['UNIF', '#fb7185'],
    ['SHUF', '#a78bfa'],
    ['OPEN', '#94a3b8'],
  ];
  let lx = padL + 4;
  for (const [lbl, col] of legend) {
    ctx.fillStyle = col;
    ctx.fillRect(lx, 3, 7, 3);
    ctx.fillText(lbl, lx + 9, 8);
    lx += 9 + lbl.length * 5.2 + 9;
  }
}

function selectClip(key) {
  currentClipKey = key;
  frameFloat = 0;
  document.querySelectorAll('.ctrl-btn[data-clip]').forEach((b) => {
    b.classList.toggle('active', b.dataset.clip === key);
  });
  const clip = data.clips[key];
  $('clip-pill').textContent = key;
  $('clip-note').textContent = clip.note;
  $('scrub').max = String(clip.n_frames - 1);
  $('scrub').value = '0';
  $('scrub-end').textContent = `${Math.round(clip.n_frames * clip.dt_ms)} ms`;

  const m = clip.metrics;
  const kpi = $('kpi-grid');
  const items = key.startsWith('escape')
    ? [
        ['z_peak (mm)', m.z_peak_mm.toFixed(2)],
        ['air_ms', `${m.air_ms.toFixed(1)} ms`],
        ['GF / TTMn', `${m.GF_hz} / ${m.TTMn_hz}`],
        ['PSI / LC4', `${m.PSI_hz} / ${m.LC4_hz}`],
        ['Upright (L)', m.upright_frac.toFixed(3)],
        ['Pop (Hz)', m.pop_hz.toFixed(2)],
      ]
    : [
        ['dx (mm)', `${m.dx_mm >= 0 ? '+' : ''}${m.dx_mm.toFixed(2)}`],
        ['Upright', m.upright_frac.toFixed(3)],
        ['|Roll| max', `${m.roll_max_deg.toFixed(1)}°`],
        ['ThC cyc', m.thc_cycles.toFixed(1)],
        ['T1L pmax', m.t1l_prox_max.toFixed(3)],
        ['aDN / pop', `${m.aDN_hz} / ${m.pop_hz}`],
      ];
  kpi.innerHTML = items.map(([k, v]) => `<div class="kpi"><span>${k}</span><strong>${v}</strong></div>`).join('');

  const posAttr = trailLine.geometry.getAttribute('position');
  for (let i = 0; i < clip.n_frames; i++) {
    const c = clip.com_mm[i];
    posAttr.setXYZ(i, c[0], c[1], 0.02);
  }
  posAttr.needsUpdate = true;
  trailLine.geometry.setDrawRange(0, 1);
  applyFrame(0);
  setCameraPreset(currentCamPreset);
}

function _rotateHingeToward(jointObj, tipObj, targetWorld, hingeAxisLocal = new THREE.Vector3(0, 0, 1)) {
  jointObj.updateWorldMatrix(true, true);
  tipObj.updateWorldMatrix(true, false);
  const jPos = new THREE.Vector3();
  const tPos = new THREE.Vector3();
  jointObj.getWorldPosition(jPos);
  tipObj.getWorldPosition(tPos);
  const jQuat = new THREE.Quaternion();
  jointObj.getWorldQuaternion(jQuat);
  const axW = hingeAxisLocal.clone().applyQuaternion(jQuat).normalize();
  const vCur = tPos.clone().sub(jPos);
  const vTgt = targetWorld.clone().sub(jPos);
  vCur.addScaledVector(axW, -vCur.dot(axW));
  vTgt.addScaledVector(axW, -vTgt.dot(axW));
  if (vCur.lengthSq() < 1e-8 || vTgt.lengthSq() < 1e-8) return;
  vCur.normalize();
  vTgt.normalize();
  const sinA = axW.dot(new THREE.Vector3().crossVectors(vCur, vTgt));
  const cosA = THREE.MathUtils.clamp(vCur.dot(vTgt), -1, 1);
  const ang = Math.atan2(sinA, cosA);
  const dq = new THREE.Quaternion().setFromAxisAngle(hingeAxisLocal, ang);
  jointObj.quaternion.multiply(dq);
}

function solveRealisticLegIK(li, targetWorld) {
  const g = GLB_LEGS[li];
  const jCoxa = realisticJoints[`${g}_coxa`];
  const rqCoxa = realisticRestQuats[`${g}_coxa`];
  const jFem = realisticJoints[`${g}_trochanterfemur`];
  const rqFem = realisticRestQuats[`${g}_trochanterfemur`];
  const jTib = realisticJoints[`${g}_tibia`];
  const rqTib = realisticRestQuats[`${g}_tibia`];
  const jTars = realisticJoints[`${g}_tarsus1`];
  const rqTars = realisticRestQuats[`${g}_tarsus1`];
  const tipObj = realisticTarsTips[LEGS[li]];
  if (!jCoxa || !jFem || !jTib || !tipObj) return;

  // Reset to clean anatomical rest pose each frame (zero drift!)
  jCoxa.quaternion.copy(rqCoxa);
  jFem.quaternion.copy(rqFem);
  jTib.quaternion.copy(rqTib);
  if (jTars && rqTars) jTars.quaternion.copy(rqTars);
  realisticRoot.updateMatrixWorld(true);

  const pCoxa = new THREE.Vector3();
  const pFem = new THREE.Vector3();
  const pKnee = new THREE.Vector3();
  const pTip = new THREE.Vector3();

  // Step 1: Rotate coxa around thorax UP (+Y) so leg plane aims straight through targetWorld
  jCoxa.getWorldPosition(pCoxa);
  tipObj.getWorldPosition(pTip);
  const hCur = new THREE.Vector3(pTip.x - pCoxa.x, 0, pTip.z - pCoxa.z);
  const hTgt = new THREE.Vector3(targetWorld.x - pCoxa.x, 0, targetWorld.z - pCoxa.z);
  if (hCur.lengthSq() > 1e-6 && hTgt.lengthSq() > 1e-6) {
    hCur.normalize();
    hTgt.normalize();
    const thorQ = new THREE.Quaternion();
    realisticRoot.getWorldQuaternion(thorQ);
    const upW = Y_AXIS.clone().applyQuaternion(thorQ).normalize();
    const sY = upW.dot(new THREE.Vector3().crossVectors(hCur, hTgt));
    const cY = THREE.MathUtils.clamp(hCur.dot(hTgt), -1, 1);
    const yawAng = THREE.MathUtils.clamp(Math.atan2(sY, cY), -1.15, 1.15);
    _qYaw.setFromAxisAngle(Y_AXIS, yawAng);
    jCoxa.quaternion.copy(_qYaw).multiply(rqCoxa);
    jCoxa.updateWorldMatrix(true, true);
  }

  // Step 2: Closed-form law of cosines on tibia hinge (local +Z) matching exact reach distance
  jFem.getWorldPosition(pFem);
  jTib.getWorldPosition(pKnee);
  tipObj.getWorldPosition(pTip);
  const vF = pKnee.clone().sub(pFem);
  const vT = pTip.clone().sub(pKnee);
  const Lf = vF.length();
  const Lt = vT.length();
  const dRaw = pFem.distanceTo(targetWorld);
  const d = THREE.MathUtils.clamp(dRaw, Math.abs(Lf - Lt) + 0.08, Lf + Lt - 0.03);

  const cosTarget = THREE.MathUtils.clamp((Lf * Lf + Lt * Lt - d * d) / (2 * Lf * Lt), -1, 1);
  const targetInterior = Math.acos(cosTarget);
  const cosCur = THREE.MathUtils.clamp(-vF.dot(vT) / Math.max(1e-6, Lf * Lt), -1, 1);
  const curInterior = Math.acos(cosCur);
  // Check which sign of local +Z bends knee downward (smaller interior angle -> shorter reach)
  const testAng = 0.05;
  jTib.quaternion.copy(rqTib).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), testAng));
  jTib.updateWorldMatrix(true, true);
  tipObj.getWorldPosition(pTip);
  const opensOnPlus = (pFem.distanceTo(pTip) > vF.clone().add(vT).length());
  const dInterior = targetInterior - curInterior;
  const tibDelta = (opensOnPlus ? 1.0 : -1.0) * dInterior;
  jTib.quaternion.copy(rqTib).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.clamp(tibDelta, -1.75, 1.4)));
  jTib.updateWorldMatrix(true, true);

  // Step 3: Rotate femur hinge (local +Z) so tarsus tip drops dead-center onto targetWorld!
  _rotateHingeToward(jFem, tipObj, targetWorld, new THREE.Vector3(0, 0, 1));
  // One tiny polish pass for near-exact alignment
  _rotateHingeToward(jFem, tipObj, targetWorld, new THREE.Vector3(0, 0, 1));
  realisticRoot.updateMatrixWorld(true);
}

function applyRealisticJoints(_jp) {
  if (!glbLoaded) return;
  flyRoot.updateMatrixWorld(true);
  for (let li = 0; li < 6; li++) {
    const lp = legPivots[li];
    if (!lp) continue;
    const tgtW = new THREE.Vector3();
    lp.tarsMesh.getWorldPosition(tgtW);
    solveRealisticLegIK(li, tgtW);
  }
}

function applyFrame(fi) {
  const clip = data.clips[currentClipKey];
  if (!clip) return;
  const idx = Math.max(0, Math.min(clip.n_frames - 1, fi));
  const com = clip.com_mm[idx];
  const rpy = clip.rpy_rad[idx];
  const jp = clip.jpos_rad[idx];
  const tf = clip.tars_bw[idx];
  const prox = clip.t1l_prox[idx] || 0;
  const mn = clip.mn36_hz[idx];
  const tt = clip.ttmn_hz[idx] || 0;

  // 1. Exact MuJoCo capsule rig
  flyRoot.position.set(com[0], com[1], com[2]);
  flyRoot.quaternion.setFromEuler(new THREE.Euler(rpy[0], rpy[1], rpy[2], 'ZYX'));

  legPivots.forEach((lp, li) => {
    const sgn = lp.side > 0 ? 1 : -1;
    lp.thcPivot.rotation.z = -sgn * jp[li * 3 + 0];
    lp.ctrPivot.rotation.x = sgn * jp[li * 3 + 1];
    lp.ftiPivot.rotation.x = -sgn * jp[li * 3 + 2];
  });

  // 2. Realistic NeuroMechFly PBR male rig (same exact 18-DoF trace!)
  if (realisticRoot && glbLoaded) {
    // Exact similarity transform q_Rx(-90°) * q_mj * q_Rx(+90°)
    realisticRoot.position.set(com[0], com[2], -com[1]);
    _qTmp.setFromEuler(_eTmp.set(rpy[0], rpy[1], rpy[2], 'ZYX'));
    realisticRoot.quaternion.copy(Q_MJ_TO_THREE).multiply(_qTmp).multiply(Q_THREE_TO_MJ);
    applyRealisticJoints(jp);
    realisticRoot.updateMatrixWorld(true);
  }
  flyRoot.updateMatrixWorld(true);

  const useReal = (rigMode === 'realistic' && glbLoaded);

  // Ground contact rings anchored to whichever rig is visible
  legPivots.forEach((lp, li) => {
    const load = Math.max(0, tf[li] || 0);
    const ring = contactRings[lp.name];
    const tipObj = useReal ? realisticTarsTips[lp.name] : lp.tarsMesh;
    if (load > 0.02 && tipObj) {
      tipObj.getWorldPosition(_vTmp);
      mjWorld.worldToLocal(_vTmp);
      ring.position.set(_vTmp.x, _vTmp.y, 0.015);
      const sc = 0.8 + Math.min(2.2, load * 1.9);
      ring.scale.set(sc, sc, 1);
      ring.material.opacity = Math.min(0.95, 0.25 + load * 0.9);
      lp.tarsMesh.material.emissive.setHex(0x0284c7);
      lp.tarsMesh.material.emissiveIntensity = Math.min(1.0, load * 1.5);
    } else {
      ring.material.opacity = 0.0;
      lp.tarsMesh.material.emissive.setHex(0x000000);
      lp.tarsMesh.material.emissiveIntensity = 0.0;
    }
  });

  // Update CoM trail
  trailLine.geometry.setDrawRange(0, Math.min(200, idx + 1));

  // Update T1L -> Eye proximity vector
  if (currentClipKey.startsWith('groom')) {
    const eObj = useReal ? realisticEyeL : eyeLSite;
    const tObj = useReal ? realisticTarsTips.T1L : tarsSites.T1L;
    if (eObj && tObj) {
      const pEye = new THREE.Vector3(), pTar = new THREE.Vector3();
      eObj.getWorldPosition(pEye); mjWorld.worldToLocal(pEye);
      tObj.getWorldPosition(pTar); mjWorld.worldToLocal(pTar);
      const attr = proxLine.geometry.getAttribute('position');
      attr.setXYZ(0, pEye.x, pEye.y, pEye.z);
      attr.setXYZ(1, pTar.x, pTar.y, pTar.z);
      attr.needsUpdate = true;
      proxLine.material.opacity = Math.min(0.95, 0.25 + prox * 1.2);
      proxLine.material.color.setHex(prox > 0.4 ? 0x34d399 : 0x2dd4bf);
    }
  } else {
    proxLine.material.opacity = 0.0;
  }

  // Loom / Cloud visual cue during escape clips
  const frac = idx / Math.max(1, clip.n_frames - 1);
  if (currentClipKey === 'escape_loom' || currentClipKey === 'escape_loom_a0') {
    const r = 0.2 + 1.55 * Math.pow(frac, 2.2);
    loomDisc.scale.set(r, r, 1);
    loomDisc.position.set(com[0] + 2.8, com[1], 1.75);
    loomDisc.material.opacity = 0.16 + 0.52 * frac;
    cloudSphere.material.opacity = 0.0;
  } else if (currentClipKey === 'escape_cloud') {
    loomDisc.material.opacity = 0.0;
    cloudSphere.position.set(com[0] + 3.4, com[1], 2.0);
    cloudSphere.material.opacity = 0.08 + 0.32 * Math.min(1, frac * 1.2);
  } else {
    loomDisc.material.opacity = 0.0;
    cloudSphere.material.opacity = 0.0;
  }

  // Badges & meters
  const tMs = Math.round(idx * clip.dt_ms);
  $('scrub').value = String(idx);
  $('scrub-t').textContent = `${tMs} ms`;
  $('frame-badge').textContent = `${idx + 1} / ${clip.n_frames}`;

  const badge = $('beh-badge');
  badge.className = 'beh-badge';
  if (currentClipKey.startsWith('groom')) {
    badge.classList.add('b-groom');
    badge.textContent = `GROOMING T1L • prox ${prox.toFixed(2)} • ${(tMs / 1000).toFixed(2)} s`;
  } else if (currentClipKey === 'escape_loom' || currentClipKey === 'escape_loom_a0') {
    badge.classList.add('b-esc');
    badge.textContent = `ESCAPE LOOM • TTMn ${tt.toFixed(0)} Hz • ${(tMs / 1000).toFixed(2)} s`;
  } else if (currentClipKey.endsWith('nodn') || currentClipKey.endsWith('nodust') || currentClipKey.endsWith('cloud')) {
    badge.classList.add('b-ctrl');
    badge.textContent = `CONTROL • ${(tMs / 1000).toFixed(2)} s`;
  } else {
    badge.textContent = `WALKING • dx ${com[0] >= 0 ? '+' : ''}${com[0].toFixed(2)} mm • ${(tMs / 1000).toFixed(2)} s`;
  }

  const rollDeg = Math.abs((rpy[0] * 180) / Math.PI);
  $('v-comx').textContent = `${com[0] >= 0 ? '+' : ''}${com[0].toFixed(2)}`;
  $('m-comx').style.width = `${Math.min(100, (Math.abs(com[0]) / 4.0) * 100)}%`;
  $('v-comz').textContent = com[2].toFixed(2);
  $('m-comz').style.width = `${Math.min(100, (com[2] / 3.5) * 100)}%`;
  $('v-roll').textContent = `${rollDeg.toFixed(1)}°`;
  $('m-roll').style.width = `${Math.min(100, (rollDeg / 90.0) * 100)}%`;
  $('v-prox').textContent = prox.toFixed(3);
  $('m-prox').style.width = `${Math.min(100, prox * 100)}%`;
  $('v-ttmn').textContent = tt.toFixed(1);
  $('m-ttmn').style.width = `${Math.min(100, (tt / 150.0) * 100)}%`;

  for (let i = 0; i < 36; i++) {
    const hz = mn ? mn[i] || 0 : 0;
    const cell = mnCells[i];
    cell.textContent = Math.round(hz).toString();
    const t = Math.min(1, hz / 220.0);
    const alpha = (0.08 + 0.78 * t).toFixed(2);
    cell.style.background = `rgba(56, 189, 248, ${alpha})`;
    cell.style.color = t > 0.55 ? '#04121f' : '#e2e8f0';
  }
}

function animate(ts) {
  requestAnimationFrame(animate);
  const dtS = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  if (playing && data) {
    const clip = data.clips[currentClipKey];
    const fps = 1000 / clip.dt_ms;
    frameFloat += dtS * fps * speed;
    if (frameFloat >= clip.n_frames) {
      if (looping) frameFloat = frameFloat % clip.n_frames;
      else { frameFloat = clip.n_frames - 1; playing = false; $('btn-play').textContent = '▶ Play'; $('btn-play').classList.remove('active'); }
    }
    applyFrame(Math.floor(frameFloat));
  }
  controls.update();
  renderer.render(scene, camera);
}

function bindUI() {
  document.querySelectorAll('.ctrl-btn[data-clip]').forEach((btn) => {
    btn.addEventListener('click', () => selectClip(btn.dataset.clip));
  });
  $('btn-play').addEventListener('click', () => {
    playing = !playing;
    $('btn-play').textContent = playing ? '⏸ Pause' : '▶ Play';
    $('btn-play').classList.toggle('active', playing);
  });
  $('btn-restart').addEventListener('click', () => {
    frameFloat = 0;
    applyFrame(0);
  });
  $('btn-loop').addEventListener('click', () => {
    looping = !looping;
    $('btn-loop').classList.toggle('active', looping);
  });
  document.querySelectorAll('#speed-row .seg').forEach((b) => {
    b.addEventListener('click', () => {
      speed = parseFloat(b.dataset.spd);
      document.querySelectorAll('#speed-row .seg').forEach((x) => x.classList.toggle('active', x === b));
    });
  });
  document.querySelectorAll('#cam-row .seg').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#cam-row .seg').forEach((x) => x.classList.toggle('active', x === b));
      setCameraPreset(b.dataset.cam);
    });
  });
  document.querySelectorAll('#rig-row .seg').forEach((b) => {
    b.addEventListener('click', () => {
      rigMode = b.dataset.rig;
      updateRigVisibility();
      applyFrame(Math.floor(frameFloat));
    });
  });
  $('scrub').addEventListener('input', (e) => {
    frameFloat = parseInt(e.target.value, 10) || 0;
    applyFrame(frameFloat);
  });
}

async function boot() {
  initMnGrid();
  const resp = await fetch('./assets/v3_embodied_traces_v8.json');
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading v3_embodied_traces_v8.json`);
  data = await resp.json();

  initThree(data.geometry);
  bindUI();

  const cl = $('caveat-list');
  cl.innerHTML = data.caveats.map((c) => `<li>${c}</li>`).join('');

  drawCxCard(data.cx_goal_swap);
  selectClip('walk_intact');
  setCameraPreset('iso');

  $('mode-badge').textContent = 'REAL TRACES';
  $('mode-badge').className = 'badge badge-live';
  lastTs = performance.now();
  requestAnimationFrame(animate);
}

boot().catch((err) => {
  console.error(err);
  $('mode-badge').textContent = 'LOAD ERROR';
});
