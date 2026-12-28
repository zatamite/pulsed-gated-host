import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';

// Group palette matching Paper Figure 1 (real FlyWire v783 EM coordinates)
const GROUP_COLORS = {
  0: [0.34, 0.42, 0.56],  // whole-brain silhouette
  1: [0.22, 0.74, 0.97],  // ALPN (cyan)
  2: [0.20, 0.83, 0.60],  // Kenyon Cells (emerald)
  3: [0.64, 0.90, 0.21],  // APL (lime)
  4: [0.98, 0.75, 0.14],  // PAM MBON (gold)
  5: [0.98, 0.44, 0.52],  // PPL1 MBON (coral)
  6: [0.96, 0.62, 0.04],  // PAM DAN (amber)
  7: [0.93, 0.28, 0.60],  // PPL1 DAN (magenta)
  8: [0.65, 0.55, 0.98],  // CX FB4O/X & PFL3 (violet)
  9: [1.00, 0.94, 0.54],  // LHPV10b1 (yellow)
  10: [0.98, 0.45, 0.09], // DNa02 (orange)
  11: [1.00, 1.00, 1.00], // MN9_L (white)
  12: [0.18, 0.83, 0.75], // DNx01/02 antennal grooming (turquoise)
  13: [0.91, 0.47, 0.98], // MDN Moonwalker backward walk (magenta)
  14: [0.98, 0.80, 0.08], // DNp01 Giant Fiber takeoff (electric yellow)
};

// Shared v2.0 live state
const live = {
  mode: 'connecting', // 'live' | 'web'
  x: 0, y: 0, z: 0, heading: 0, speed: 10, proboscis: 0,
  lh1: [28, 0], lh2: [-28, 0],
  swapped: false, wash: false, wash_ms: 0,
  sugar_vol: 1.0, meals: 0, feeding: false, flying: false,
  energy: 1.0, health: 1.0, alive: true, cause: '', surv_s: 0,
  behavior: 'walk', groom_hz: 0, mdn_hz: 0,
  dw: 0, mem1: 0, mem2: 0,
  mn9: 0, dnaL: 0, dnaR: 0, pam: 0, ppl1: 0, mbonP: 0, mbonL: 0,
  val: 0, gate: 0.04, drift: 0, kc: 0, sim_ms: 0, rt: 0,
  jitter: 0, gateMode: 'local', reflexMode: 0, reflexTimer: 0,
  paused: false, xray: false, zoomMB: false,
};
let prevMeals = 0;
let prevAlive = true;
let prevFlying = false;
let isMobileView = window.matchMedia('(max-width: 900px)').matches;
let activeMobTab = 'arena';

// ============================================================================
// Synthesized Web Audio API Soundscape (zero external audio files!)
// ============================================================================
let audioCtx = null;
let soundOn = false;
let buzzOsc = null, buzzGain = null;

function initAudio() {
  if (audioCtx) return;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return;
  audioCtx = new AC();
  buzzOsc = audioCtx.createOscillator();
  buzzOsc.type = 'sawtooth';
  buzzOsc.frequency.value = 205;
  const bp = audioCtx.createBiquadFilter();
  bp.type = 'bandpass'; bp.frequency.value = 240; bp.Q.value = 2.0;
  buzzGain = audioCtx.createGain();
  buzzGain.gain.value = 0.0;
  buzzOsc.connect(bp).connect(buzzGain).connect(audioCtx.destination);
  buzzOsc.start();
}

function playTone(freq, dur, vol = 0.06, type = 'sine', slideTo = null) {
  if (!soundOn || !audioCtx) return;
  const now = audioCtx.currentTime;
  const o = audioCtx.createOscillator();
  const g = audioCtx.createGain();
  o.type = type;
  o.frequency.setValueAtTime(freq, now);
  if (slideTo) o.frequency.exponentialRampToValueAtTime(slideTo, now + dur);
  g.gain.setValueAtTime(vol, now);
  g.gain.exponentialRampToValueAtTime(0.0001, now + dur);
  o.connect(g).connect(audioCtx.destination);
  o.start(now);
  o.stop(now + dur + 0.02);
}

document.getElementById('btn-sound').addEventListener('click', (e) => {
  soundOn = !soundOn;
  if (soundOn) { initAudio(); audioCtx?.resume(); playTone(660, 0.12, 0.05); }
  else if (buzzGain) buzzGain.gain.value = 0;
  e.currentTarget.textContent = soundOn ? '🔊' : '🔇';
});

// Sparklines
const HIST = 90;
const hist = {
  val: new Array(HIST).fill(0),
  dna: new Array(HIST).fill(0),
  mn9: new Array(HIST).fill(0),
  gate: new Array(HIST).fill(0),
  drift: new Array(HIST).fill(0),
  dw: new Array(HIST).fill(0),
};
function pushHist(key, v) {
  const arr = hist[key];
  arr.push(v);
  if (arr.length > HIST) arr.shift();
}
function drawSpark(id, arr, color, minV, maxV) {
  const c = document.getElementById(id);
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.lineWidth = 1;
  if (minV < 0 && maxV > 0) {
    const y0 = h - ((0 - minV) / (maxV - minV)) * (h - 4) - 2;
    ctx.beginPath(); ctx.moveTo(0, y0); ctx.lineTo(w, y0); ctx.stroke();
  }
  ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.beginPath();
  for (let i = 0; i < arr.length; i++) {
    const x = (i / (arr.length - 1)) * w;
    const t = Math.max(0, Math.min(1, (arr[i] - minV) / Math.max(1e-6, maxV - minV)));
    const y = h - t * (h - 4) - 2;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

// ============================================================================
// 1. MACRO-LAB 3D ARENA (PMREM Studio Env + Subtle UnrealBloom + Clearcoat Drops)
// ============================================================================
const arenaWrap = document.getElementById('arena-canvas-wrap');
const arenaScene = new THREE.Scene();
arenaScene.background = new THREE.Color('#070b14');
arenaScene.fog = new THREE.FogExp2('#070b14', 0.0038);

const arenaCam = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.5, 500);
arenaCam.position.set(0, 82, 102);

const arenaRenderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
arenaRenderer.setPixelRatio(Math.min(window.devicePixelRatio, isMobileView ? 1.5 : 2));
arenaRenderer.setSize(window.innerWidth, window.innerHeight);
arenaRenderer.toneMapping = THREE.ACESFilmicToneMapping;
arenaRenderer.toneMappingExposure = 1.18;
arenaRenderer.shadowMap.enabled = true;
arenaRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
arenaWrap.appendChild(arenaRenderer.domElement);

// Studio PMREM reflections for amber chitin, ruby eyes, and obsidian glass
const pmrem = new THREE.PMREMGenerator(arenaRenderer);
arenaScene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
arenaScene.environmentIntensity = 0.58;

// Subtle selective bloom post-processing (fallback cleanly if unavailable)
let composer = null;
try {
  composer = new EffectComposer(arenaRenderer);
  composer.addPass(new RenderPass(arenaScene, arenaCam));
  composer.addPass(new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight), 0.24, 0.35, 0.88
  ));
} catch (err) {
  console.warn('Bloom composer disabled, using standard renderer:', err);
  composer = null;
}

const controls = new OrbitControls(arenaCam, arenaRenderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI * 0.485;
controls.minDistance = 8;
controls.maxDistance = 210;
controls.target.set(0, 2, 0);

// Studio 3-point + hemisphere lights
arenaScene.add(new THREE.HemisphereLight('#cfe0fc', '#1e293b', 0.85));
const keyLight = new THREE.DirectionalLight('#fff5e6', 2.4);
keyLight.position.set(50, 95, 60);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 10; keyLight.shadow.camera.far = 250;
keyLight.shadow.camera.left = -80; keyLight.shadow.camera.right = 80;
keyLight.shadow.camera.top = 80; keyLight.shadow.camera.bottom = -80;
arenaScene.add(keyLight);

const rimLight = new THREE.DirectionalLight('#38bdf8', 1.25);
rimLight.position.set(-70, 38, -60);
arenaScene.add(rimLight);

const warmFill = new THREE.PointLight('#fbbf24', 0.7, 160);
warmFill.position.set(28, 22, 0);
arenaScene.add(warmFill);

// Obsidian backlit glass Petri dish (R = 66 mm)
const dish = new THREE.Mesh(
  new THREE.CircleGeometry(66, 96),
  new THREE.MeshStandardMaterial({ color: '#0c1322', roughness: 0.32, metalness: 0.35 })
);
dish.rotation.x = -Math.PI / 2;
dish.receiveShadow = true;
arenaScene.add(dish);

const ringMat = new THREE.LineBasicMaterial({ color: '#334155', transparent: true, opacity: 0.52 });
for (const r of [15, 30, 45, 60, 66]) {
  const pts = [];
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * r, 0.08, Math.sin(a) * r));
  }
  arenaScene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
}
const wallMat = new THREE.MeshPhysicalMaterial({
  color: '#1e293b', roughness: 0.1, metalness: 0.1,
  transparent: true, opacity: 0.38, side: THREE.DoubleSide,
});
const wall = new THREE.Mesh(new THREE.CylinderGeometry(66.5, 66.5, 5.2, 96, 1, true), wallMat);
wall.position.y = 2.6;
arenaScene.add(wall);

// Procedural hexagonal ommatidia bump texture for realistic compound eyes
function makeEyeBumpTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#555';
  ctx.fillRect(0, 0, 128, 128);
  const step = 8;
  for (let y = 0; y < 136; y += step * 0.866) {
    const row = Math.round(y / (step * 0.866));
    const ox = (row % 2) * (step / 2);
    for (let x = -step; x < 136; x += step) {
      const g = ctx.createRadialGradient(x + ox, y, 0.5, x + ox, y, step * 0.45);
      g.addColorStop(0, '#fff');
      g.addColorStop(1, '#222');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x + ox, y, step * 0.45, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}
const eyeBumpTex = makeEyeBumpTexture();

// Clearcoat liquid odor droplets + volumetric glow + rising aroma mist!
function makePlumeTexture(hexInner, hexOuter) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(128, 128, 6, 128, 128, 128);
  g.addColorStop(0, hexInner);
  g.addColorStop(0.32, hexOuter);
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
}
const texSugar = makePlumeTexture('rgba(52,211,153,0.92)', 'rgba(16,185,129,0.28)');
const texBitter = makePlumeTexture('rgba(251,113,133,0.88)', 'rgba(225,29,72,0.24)');

function makeMistTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0.0, 'rgba(255,255,255,0.95)');
  g.addColorStop(0.28, 'rgba(255,255,255,0.48)');
  g.addColorStop(0.62, 'rgba(255,255,255,0.12)');
  g.addColorStop(1.0, 'rgba(255,255,255,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const mistBokehTex = makeMistTexture();

function createAromaMist(hexColor) {
  const N = 48;
  const pos = new Float32Array(N * 3);
  const baseX = new Float32Array(N);
  const baseZ = new Float32Array(N);
  const phase = new Float32Array(N);
  const vel = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = Math.random() * 9.5;
    baseX[i] = Math.cos(a) * r;
    baseZ[i] = Math.sin(a) * r;
    pos[i * 3] = baseX[i];
    pos[i * 3 + 1] = 0.4 + Math.random() * 11.5;
    pos[i * 3 + 2] = baseZ[i];
    phase[i] = Math.random() * Math.PI * 2;
    vel[i] = 1.2 + Math.random() * 2.1;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({
    color: hexColor, map: mistBokehTex, size: 3.6, transparent: true, opacity: 0.42,
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
  });
  const pts = new THREE.Points(geo, mat);
  pts.userData = { vel, baseX, baseZ, phase };
  return pts;
}

function createPlumeGroup(tex, hexColor) {
  const grp = new THREE.Group();
  const disc = new THREE.Mesh(
    new THREE.PlaneGeometry(54, 54),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })
  );
  disc.rotation.x = -Math.PI / 2;
  disc.position.y = 0.22;
  grp.add(disc);

  // Glossy meniscus liquid dome (scales smoothly down as fly drinks!)
  const dropGeo = new THREE.SphereGeometry(5.2, 32, 20, 0, Math.PI * 2, 0, Math.PI * 0.52);
  dropGeo.scale(1.0, 0.52, 1.0);
  const dropMat = new THREE.MeshPhysicalMaterial({
    color: hexColor,
    emissive: hexColor,
    emissiveIntensity: 0.65,
    roughness: 0.08,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
    transparent: true,
    opacity: 0.88,
  });
  const drop = new THREE.Mesh(dropGeo, dropMat);
  drop.position.y = 0.1;
  drop.castShadow = true;
  grp.add(drop);

  const mist = createAromaMist(hexColor);
  grp.add(mist);
  grp.userData = { disc, drop, mist };
  return grp;
}

const plume1 = createPlumeGroup(texSugar, '#10b981');
const plume2 = createPlumeGroup(texBitter, '#f43f5e');
plume1.position.set(28, 0, 0);
plume2.position.set(-28, 0, 0);
arenaScene.add(plume1, plume2);

function updatePlumeColors() {
  const p1Sugar = !live.swapped;
  const apply = (p, isSug) => {
    const c = isSug ? '#10b981' : '#f43f5e';
    p.userData.disc.material.map = isSug ? texSugar : texBitter;
    p.userData.drop.material.color.set(c);
    p.userData.drop.material.emissive.set(c);
    p.userData.mist.material.color.set(c);
  };
  apply(plume1, p1Sugar);
  apply(plume2, !p1Sugar);
  const m1l = document.getElementById('mem1-lbl');
  const m2l = document.getElementById('mem2-lbl');
  if (m1l && m2l) {
    m1l.className = `mem-lbl ${p1Sugar ? 'mem-emerald' : 'mem-coral'}`;
    m2l.className = `mem-lbl ${p1Sugar ? 'mem-coral' : 'mem-emerald'}`;
  }
  const leg = document.getElementById('plume-legend');
  if (leg) {
    leg.textContent = p1Sugar
      ? 'Emerald nectar = Sugar (consumable) · Coral = Bitter poison.'
      : 'SWAPPED: Coral = Bitter (LH_Odor1) · Emerald = Sugar (LH_Odor2).';
  }
}

// Trajectory ribbon
const TRAIL_MAX = 260;
const trailPos = new Float32Array(TRAIL_MAX * 3);
const trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
const trailLine = new THREE.Line(
  trailGeo,
  new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.60 })
);
arenaScene.add(trailLine);
let trailCount = 0;
function pushTrail(x, z, y = 0.55) {
  if (trailCount < TRAIL_MAX) {
    trailPos[trailCount * 3] = x; trailPos[trailCount * 3 + 1] = y; trailPos[trailCount * 3 + 2] = z;
    trailCount++;
  } else {
    trailPos.copyWithin(0, 3);
    trailPos[(TRAIL_MAX - 1) * 3] = x; trailPos[(TRAIL_MAX - 1) * 3 + 1] = y; trailPos[(TRAIL_MAX - 1) * 3 + 2] = z;
  }
  trailGeo.setDrawRange(0, trailCount);
  trailGeo.attributes.position.needsUpdate = true;
}

// Rigged PBR NeuroMechFly v2
const flyRoot = new THREE.Group();
arenaScene.add(flyRoot);
const joints = {};
const restQuats = {};
const headMeshes = [];
let miniBrainGroup = null;
let miniBeamLines = null;
let miniTractLines = null;
let miniPulsePts = null;
const FLY_SCALE = 3.1;

new GLTFLoader().load('./assets/neuromechfly_rigged.glb', (gltf) => {
  const model = gltf.scene;
  model.scale.setScalar(FLY_SCALE);
  model.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      if (obj.name.includes('_eye')) {
        obj.material = obj.material.clone();
        obj.material.bumpMap = eyeBumpTex;
        obj.material.bumpScale = 0.015;
        obj.material.roughness = 0.14;
        obj.material.clearcoat = 0.85;
        headMeshes.push(obj);
      } else if (obj.name.includes('c_head') || obj.name.includes('c_thorax')) {
        obj.material = obj.material.clone();
        obj.material.roughness = 0.30;
        headMeshes.push(obj);
      } else if (obj.name.includes('_wing')) {
        obj.material = obj.material.clone();
        obj.material.transparent = true;
        obj.material.opacity = 0.36;
        obj.material.depthWrite = false;
        obj.material.side = THREE.DoubleSide;
        obj.material.iridescence = 0.85;
      }
    }
    if (obj.name) {
      joints[obj.name] = obj;
      restQuats[obj.name] = obj.quaternion.clone();
    }
  });
  flyRoot.add(model);
  if (miniBrainGroup && joints['c_head']) {
    miniBrainGroup.scale.setScalar(0.32);
    miniBrainGroup.position.set(0.05, 0.08, 0);
    joints['c_head'].add(miniBrainGroup);
  }
  if (miniBeamLines && joints['c_head']) {
    miniBeamLines.scale.setScalar(0.32);
    miniBeamLines.position.set(0.05, 0.08, 0);
    joints['c_head'].add(miniBeamLines);
  }
  if (miniTractLines && joints['c_head']) {
    miniTractLines.scale.setScalar(0.32);
    miniTractLines.position.set(0.05, 0.08, 0);
    joints['c_head'].add(miniTractLines);
  }
  if (miniPulsePts && joints['c_head']) {
    miniPulsePts.scale.setScalar(0.32);
    miniPulsePts.position.set(0.05, 0.08, 0);
    joints['c_head'].add(miniPulsePts);
  }
  setStatus('Macro-lab arena ready! Watch the fly hunt, drink, buzz-fly, and learn.');
});

// ============================================================================
// 2. DOCKED 3D HOLOGRAPHIC CONNECTOME + LIVE REWIRING BEAMS (Plasticity Theater)
// ============================================================================
const brainWrap = document.getElementById('brain-canvas-wrap');
const brainScene = new THREE.Scene();
const brainCam = new THREE.PerspectiveCamera(42, brainWrap.clientWidth / Math.max(1, brainWrap.clientHeight), 0.1, 30);
brainCam.position.set(0, 0.15, 1.85);

const brainRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
brainRenderer.setPixelRatio(Math.min(window.devicePixelRatio, isMobileView ? 1.5 : 2));
brainRenderer.setSize(brainWrap.clientWidth, brainWrap.clientHeight);
brainRenderer.toneMapping = THREE.ACESFilmicToneMapping;
brainRenderer.toneMappingExposure = isMobileView ? 0.82 : 0.96;
brainWrap.appendChild(brainRenderer.domElement);

if (isMobileView) {
  brainCam.position.set(0, 0.14, 2.25);
}

let brainMainMat = null;
let brainTractMat = null;
let brainPulseMat = null;
let brainShellMat = null;

const brainCtrl = new OrbitControls(brainCam, brainRenderer.domElement);
brainCtrl.enableDamping = true;
brainCtrl.autoRotate = true;
brainCtrl.autoRotateSpeed = 0.55;
brainCtrl.enablePan = false;

let brainXYZ = null;
let brainGroupIds = null;
let brainGlowAttr = null;
let brainGlowArr = null;
let brainCount = 0;
let kcPool = [], pamMbonPool = [], ppl1MbonPool = [], groomPool = [], mdnPool = [];
let mbCenter = new THREE.Vector3(0.0, 0.25, -0.15);

// Real FlyWire v783 anatomical waypoints (computed from v783_brain_3d.bin on load)
const anatWaypoints = {
  alL: [-0.168, 0.108, 0.224], alR: [0.201, 0.090, 0.264],
  calyxL: [-0.226, 0.333, -0.075], calyxR: [0.281, 0.313, -0.010],
  mbL: [-0.169, 0.275, 0.221], mbR: [0.172, 0.245, 0.266],
  cxL: [-0.118, 0.318, 0.089], cxR: [0.134, 0.314, 0.106],
  pedL: [-0.171, 0.261, 0.058], pedR: [0.195, 0.236, 0.114],
  maltL: [-0.248, 0.295, 0.095], maltR: [0.290, 0.276, 0.145],
};

// Curved 3D axonal fiber strands (cubic Bézier) + traveling action-potential pulses
const tractCurves = []; // each: { p0, p1, p2, p3, col }
let pulseGeo = null;
let pulseState = []; // each: { curveIdx, t, speed }

function evalCubicBezier(p0, p1, p2, p3, t, out) {
  const mt = 1 - t;
  const mt2 = mt * mt;
  const t2 = t * t;
  const w0 = mt2 * mt;
  const w1 = 3 * mt2 * t;
  const w2 = 3 * mt * t2;
  const w3 = t2 * t;
  out[0] = w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0];
  out[1] = w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1];
  out[2] = w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + w3 * p3[2];
}

function hashPair(a, b, salt) {
  let h = (Math.imul(a + 1, 73856093) ^ Math.imul(b + 1, 19349663) ^ Math.imul(salt + 1, 83492791)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85EBCA6B) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return (h / 4294967296) * 2.0 - 1.0;
}

function computeAnatomicalWaypoints(xyz, groups, N) {
  const acc = {};
  const add = (key, x, y, z) => {
    if (!acc[key]) acc[key] = [0, 0, 0, 0];
    acc[key][0] += x; acc[key][1] += y; acc[key][2] += z; acc[key][3]++;
  };
  for (let i = 0; i < N; i++) {
    const g = groups[i];
    if (g === 255) continue;
    const x = xyz[i * 3], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
    const side = x < 0 ? 'L' : 'R';
    if (g === 1) add(`al${side}`, x, y, z);
    else if (g === 2) add(`calyx${side}`, x, y, z);
    else if (g === 4 || g === 5) add(`mb${side}`, x, y, z);
    else if (g === 8) add(`cx${side}`, x, y, z);
  }
  const avg = (k, fallback) => {
    const a = acc[k];
    return a && a[3] > 0 ? [a[0] / a[3], a[1] / a[3], a[2] / a[3]] : fallback.slice();
  };
  const lerp3 = (u, v, t) => [u[0] + (v[0] - u[0]) * t, u[1] + (v[1] - u[1]) * t, u[2] + (v[2] - u[2]) * t];
  for (const s of ['L', 'R']) {
    anatWaypoints[`al${s}`] = avg(`al${s}`, anatWaypoints[`al${s}`]);
    anatWaypoints[`calyx${s}`] = avg(`calyx${s}`, anatWaypoints[`calyx${s}`]);
    anatWaypoints[`mb${s}`] = avg(`mb${s}`, anatWaypoints[`mb${s}`]);
    anatWaypoints[`cx${s}`] = avg(`cx${s}`, anatWaypoints[`cx${s}`]);
    const c = anatWaypoints[`calyx${s}`];
    const m = anatWaypoints[`mb${s}`];
    const a = anatWaypoints[`al${s}`];
    // Mushroom Body pedunculus stalk elbows tucked slightly ventromedially between calyx and MB lobes
    const pedMid = lerp3(c, m, 0.55);
    anatWaypoints[`ped${s}`] = [pedMid[0] * 0.88, pedMid[1] - 0.04, lerp3(c, m, 0.45)[2]];
    // mALT highway curves dorsolaterally from ALPN around CX up to the calyx
    const maltMid = lerp3(a, c, 0.52);
    anatWaypoints[`malt${s}`] = [maltMid[0] * 1.18 + (s === 'L' ? -0.045 : 0.045), maltMid[1] + 0.075, maltMid[2] + 0.03];
  }
}

function buildGhostBrainShell(xyz, groups, N) {
  // Compute real FlyWire v783 centroid directly from valid EM coordinates
  let cx = 0, cy = 0, cz = 0, validCnt = 0;
  for (let i = 0; i < N; i++) {
    if (groups[i] === 255) continue;
    cx += xyz[i * 3]; cy += xyz[i * 3 + 1]; cz += xyz[i * 3 + 2];
    validCnt++;
  }
  if (validCnt === 0) return null;
  cx /= validCnt; cy /= validCnt; cz /= validCnt;

  const rx = 1.08, ry = 0.52, rz = 0.36;
  const NLAT = 28, NLON = 56;
  const nBins = NLAT * NLON;
  // Quantized radius histogram per spherical bin (64 levels in [0, 1.45]) for fast O(N) 95th-percentile envelope
  const Q = 64, RMAX = 1.45;
  const hist = new Uint16Array(nBins * Q);
  const counts = new Uint32Array(nBins);

  for (let i = 0; i < N; i++) {
    if (groups[i] === 255) continue;
    const dx = (xyz[i * 3] - cx) / rx;
    const dy = (xyz[i * 3 + 1] - cy) / ry;
    const dz = (xyz[i * 3 + 2] - cz) / rz;
    const r = Math.hypot(dx, dy, dz);
    if (r < 0.05) continue;
    const lat = Math.asin(Math.max(-1, Math.min(1, dy / r)));
    const lon = Math.atan2(dz, dx);
    const ilat = Math.min(NLAT - 1, Math.max(0, Math.floor(((lat + Math.PI * 0.5) / Math.PI) * NLAT)));
    const ilon = Math.min(NLON - 1, Math.max(0, Math.floor(((lon + Math.PI) / (Math.PI * 2)) * NLON)));
    const b = ilat * NLON + ilon;
    const q = Math.min(Q - 1, Math.max(0, Math.floor((r / RMAX) * Q)));
    hist[b * Q + q]++;
    counts[b]++;
  }

  let rad = new Float32Array(nBins);
  const filled = new Uint8Array(nBins);
  for (let b = 0; b < nBins; b++) {
    const cnt = counts[b];
    if (cnt >= 3) {
      const target = Math.max(1, Math.floor(cnt * 0.95));
      let acc = 0, qFound = Q - 1;
      const base = b * Q;
      for (let q = 0; q < Q; q++) {
        acc += hist[base + q];
        if (acc >= target) { qFound = q; break; }
      }
      rad[b] = ((qFound + 0.5) / Q) * RMAX;
      filled[b] = 1;
    }
  }

  // Fill any empty bins (poles/sparse crevices) iteratively from spherical neighbors
  for (let pass = 0; pass < 6; pass++) {
    const nextR = rad.slice();
    const nextF = filled.slice();
    for (let ilat = 0; ilat < NLAT; ilat++) {
      for (let ilon = 0; ilon < NLON; ilon++) {
        const b = ilat * NLON + ilon;
        if (filled[b]) continue;
        let sum = 0, n = 0;
        for (let dlat = -1; dlat <= 1; dlat++) {
          const nl = ilat + dlat;
          if (nl < 0 || nl >= NLAT) continue;
          for (let dlon = -1; dlon <= 1; dlon++) {
            const no = (ilon + dlon + NLON) % NLON;
            const nb = nl * NLON + no;
            if (filled[nb]) { sum += rad[nb]; n++; }
          }
        }
        if (n > 0) { nextR[b] = sum / n; nextF[b] = 1; }
      }
    }
    rad = nextR;
    filled.set(nextF);
  }
  for (let b = 0; b < nBins; b++) if (!filled[b]) rad[b] = 0.72;

  // 3 passes of spherical Laplacian smoothing for a silky bilobed butterfly neuropil hull
  for (let pass = 0; pass < 3; pass++) {
    const nextR = new Float32Array(nBins);
    for (let ilat = 0; ilat < NLAT; ilat++) {
      const up = Math.min(NLAT - 1, ilat + 1);
      const dn = Math.max(0, ilat - 1);
      for (let ilon = 0; ilon < NLON; ilon++) {
        const lt = (ilon - 1 + NLON) % NLON;
        const rt = (ilon + 1) % NLON;
        const b = ilat * NLON + ilon;
        const avgN = 0.25 * (rad[up * NLON + ilon] + rad[dn * NLON + ilon] + rad[ilat * NLON + lt] + rad[ilat * NLON + rt]);
        nextR[b] = rad[b] * 0.48 + avgN * 0.52;
      }
    }
    rad = nextR;
  }

  // Gentle 0.30 bilateral X-symmetry smoothing (reflects x -> -x via lon -> pi - lon)
  const symR = new Float32Array(nBins);
  for (let ilat = 0; ilat < NLAT; ilat++) {
    for (let ilon = 0; ilon < NLON; ilon++) {
      const lon = ((ilon + 0.5) / NLON) * Math.PI * 2 - Math.PI;
      const mLon = Math.atan2(Math.sin(lon), -Math.cos(lon));
      const milon = Math.min(NLON - 1, Math.max(0, Math.floor(((mLon + Math.PI) / (Math.PI * 2)) * NLON)));
      const b = ilat * NLON + ilon;
      const mb = ilat * NLON + milon;
      symR[b] = rad[b] * 0.70 + rad[mb] * 0.30;
    }
  }
  rad = symR;

  // Build closed indexed spherical grid (NLAT+1 rings x NLON+1 wrapped seam columns)
  const nRows = NLAT + 1, nCols = NLON + 1;
  const verts = new Float32Array(nRows * nCols * 3);
  const pad = 1.045;
  const sampleR = (ilat, ilon) => {
    if (ilat < 0) {
      let s = 0;
      for (let j = 0; j < NLON; j++) s += rad[j];
      return s / NLON;
    }
    if (ilat >= NLAT) {
      let s = 0;
      for (let j = 0; j < NLON; j++) s += rad[(NLAT - 1) * NLON + j];
      return s / NLON;
    }
    return rad[ilat * NLON + ((ilon + NLON) % NLON)];
  };

  for (let r = 0; r < nRows; r++) {
    const lat = -Math.PI * 0.5 + (r / NLAT) * Math.PI;
    const cl = Math.cos(lat), sl = Math.sin(lat);
    for (let c = 0; c < nCols; c++) {
      const lon = -Math.PI + ((c % NLON) / NLON) * Math.PI * 2;
      let rr;
      if (r === 0) rr = sampleR(-1, 0);
      else if (r === NLAT) rr = sampleR(NLAT, 0);
      else rr = 0.5 * (sampleR(r - 1, c) + sampleR(r, c));
      const idx = (r * nCols + c) * 3;
      verts[idx] = cx + rr * cl * Math.cos(lon) * rx * pad;
      verts[idx + 1] = cy + rr * sl * ry * pad;
      verts[idx + 2] = cz + rr * cl * Math.sin(lon) * rz * pad;
    }
  }

  const indices = [];
  for (let r = 0; r < NLAT; r++) {
    for (let c = 0; c < NLON; c++) {
      const i00 = r * nCols + c;
      const i10 = (r + 1) * nCols + c;
      const i01 = i00 + 1;
      const i11 = i10 + 1;
      indices.push(i00, i10, i01);
      indices.push(i01, i10, i11);
    }
  }

  const shellGeo = new THREE.BufferGeometry();
  shellGeo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  shellGeo.setIndex(indices);
  shellGeo.computeVertexNormals();

  // Fresnel-only translucent shell (NormalBlending so it never washes out interior neurons!)
  const shellMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    blending: THREE.NormalBlending,
    uniforms: {
      uRimOpacity: { value: isMobileView ? 0.22 : 0.30 },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec3 vNormal;
      varying vec3 vViewDir;
      uniform float uRimOpacity;
      void main() {
        float ndv = abs(dot(normalize(vNormal), normalize(vViewDir)));
        float rim = pow(1.0 - ndv, 2.5);
        vec3 col = mix(vec3(0.24, 0.48, 0.82), vec3(0.58, 0.90, 1.0), rim);
        float alpha = clamp(0.016 + rim * uRimOpacity, 0.0, 0.34);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  const shellMesh = new THREE.Mesh(shellGeo, shellMat);
  shellMesh.renderOrder = -1;
  brainScene.add(shellMesh);
  return shellMat;
}

function buildAxonalTractWeb(xyz, groups, N) {
  const pools = {};
  for (let i = 0; i < N; i++) {
    const g = groups[i];
    if (g >= 1 && g <= 14) {
      if (!pools[g]) pools[g] = [];
      pools[g].push(i);
    }
  }
  // Real FlyWire anatomical pathways: [srcGroup, dstGroup, strandCount, routeType]
  const pathways = [
    [1, 2, 130, 'malt'],  // ALPN -> Kenyon Cells via mALT
    [2, 4, 110, 'ped'],   // KC -> PAM MBON via Pedunculus
    [2, 5, 110, 'ped'],   // KC -> PPL1 MBON via Pedunculus
    [4, 8, 42, 'cx'],     // PAM MBON -> CX / PFL3 steering
    [5, 8, 42, 'cx'],     // PPL1 MBON -> CX / PFL3 steering
    [9, 10, 26, 'arch'],  // LHPV10b1 -> DNa02 innate express
    [12, 8, 14, 'arch'],  // JO/DNx grooming -> CX
    [13, 10, 12, 'arch'], // MDN Moonwalker -> motor hub
  ];
  let seed = 783138;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

  const SEGS = 14;
  const posArr = [];
  const colArr = [];
  const aOut = [0, 0, 0], bOut = [0, 0, 0];

  for (const [sg, dg, count, route] of pathways) {
    const sp = pools[sg], dp = pools[dg];
    if (!sp || !sp.length || !dp || !dp.length) continue;
    const spL = sp.filter((idx) => xyz[idx * 3] < 0);
    const spR = sp.filter((idx) => xyz[idx * 3] >= 0);
    const dpL = dp.filter((idx) => xyz[idx * 3] < 0);
    const dpR = dp.filter((idx) => xyz[idx * 3] >= 0);
    const c0 = GROUP_COLORS[sg] || [0.5, 0.7, 1.0];
    const c1 = GROUP_COLORS[dg] || [1.0, 0.8, 0.4];

    for (let k = 0; k < count; k++) {
      let i0, i1;
      if (route === 'malt' || route === 'ped' || route === 'cx') {
        const useLeft = (k % 2 === 0);
        const sArr = (useLeft ? spL : spR);
        const dArr = (useLeft ? dpL : dpR);
        const sPool = sArr.length ? sArr : sp;
        const dPool = dArr.length ? dArr : dp;
        i0 = sPool[Math.floor(rnd() * sPool.length)];
        i1 = dPool[Math.floor(rnd() * dPool.length)];
      } else {
        i0 = sp[Math.floor(rnd() * sp.length)];
        i1 = dp[Math.floor(rnd() * dp.length)];
      }
      const p0 = [xyz[i0 * 3], xyz[i0 * 3 + 1], xyz[i0 * 3 + 2]];
      const p3 = [xyz[i1 * 3], xyz[i1 * 3 + 1], xyz[i1 * 3 + 2]];
      const s = p0[0] < 0 ? 'L' : 'R';
      const jx = (rnd() - 0.5) * 0.055;
      const jy = (rnd() - 0.5) * 0.045;
      const jz = (rnd() - 0.5) * 0.045;
      let p1, p2;
      if (route === 'malt') {
        const w = anatWaypoints[`malt${s}`];
        p1 = [w[0] + jx, w[1] + jy, w[2] + jz];
        p2 = [p3[0] * 0.92 + w[0] * 0.08 + jx * 0.5, w[1] + 0.04 + jy * 0.5, p3[2] + 0.06 + jz * 0.5];
      } else if (route === 'ped') {
        const w = anatWaypoints[`ped${s}`];
        const yBias = dg === 4 ? 0.025 : -0.025;
        p1 = [p0[0] * 0.45 + w[0] * 0.55 + jx, p0[1] * 0.40 + w[1] * 0.60 + jy, p0[2] * 0.45 + w[2] * 0.55 + jz];
        p2 = [w[0] * 0.52 + p3[0] * 0.48 + jx * 0.7, w[1] * 0.48 + p3[1] * 0.52 + yBias + jy * 0.7, w[2] * 0.40 + p3[2] * 0.60 + jz * 0.7];
      } else if (route === 'cx') {
        const w = anatWaypoints[`cx${s}`];
        p1 = [p0[0] * 0.55 + w[0] * 0.45 + jx, p0[1] * 0.45 + w[1] * 0.55 + 0.05 + jy, p0[2] * 0.50 + w[2] * 0.50 + jz];
        p2 = [w[0] * 0.65 + p3[0] * 0.35 + jx * 0.6, w[1] + 0.03 + jy * 0.6, w[2] * 0.65 + p3[2] * 0.35 + jz * 0.6];
      } else {
        const mx = (p0[0] + p3[0]) * 0.5;
        const my = (p0[1] + p3[1]) * 0.5;
        const mz = (p0[2] + p3[2]) * 0.5;
        const norm = Math.max(0.05, Math.hypot(mx, my, mz));
        const arch = 0.08 + rnd() * 0.12;
        p1 = [p0[0] * 0.65 + mx * 0.35 + (mx / norm) * arch + jx, p0[1] * 0.65 + my * 0.35 + (my / norm) * arch + jy, p0[2] * 0.65 + mz * 0.35 + (mz / norm) * arch + jz];
        p2 = [p3[0] * 0.65 + mx * 0.35 + (mx / norm) * arch - jx, p3[1] * 0.65 + my * 0.35 + (my / norm) * arch + jy, p3[2] * 0.65 + mz * 0.35 + (mz / norm) * arch - jz];
      }
      tractCurves.push({ p0, p1, p2, p3, col: [(c0[0] + c1[0]) * 0.5, (c0[1] + c1[1]) * 0.5, (c0[2] + c1[2]) * 0.5] });
      for (let seg = 0; seg < SEGS; seg++) {
        const t0 = seg / SEGS, t1 = (seg + 1) / SEGS;
        evalCubicBezier(p0, p1, p2, p3, t0, aOut);
        evalCubicBezier(p0, p1, p2, p3, t1, bOut);
        posArr.push(aOut[0], aOut[1], aOut[2], bOut[0], bOut[1], bOut[2]);
        colArr.push(
          c0[0] + (c1[0] - c0[0]) * t0, c0[1] + (c1[1] - c0[1]) * t0, c0[2] + (c1[2] - c0[2]) * t0,
          c0[0] + (c1[0] - c0[0]) * t1, c0[1] + (c1[1] - c0[1]) * t1, c0[2] + (c1[2] - c0[2]) * t1
        );
      }
    }
  }

  const tractGeo = new THREE.BufferGeometry();
  tractGeo.setAttribute('position', new THREE.Float32BufferAttribute(posArr, 3));
  tractGeo.setAttribute('color', new THREE.Float32BufferAttribute(colArr, 3));
  const tractMat = new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: isMobileView ? 0.16 : 0.20,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const tractLines = new THREE.LineSegments(tractGeo, tractMat);
  brainScene.add(tractLines);

  // 110 traveling action-potential pulses sliding along the curved anatomical highways
  const N_PULSE = Math.min(110, tractCurves.length);
  const pPos = new Float32Array(N_PULSE * 3);
  const pCol = new Float32Array(N_PULSE * 3);
  pulseState = [];
  for (let i = 0; i < N_PULSE; i++) {
    const cIdx = Math.floor(rnd() * tractCurves.length);
    const cv = tractCurves[cIdx];
    const t = rnd();
    evalCubicBezier(cv.p0, cv.p1, cv.p2, cv.p3, t, aOut);
    pPos[i * 3] = aOut[0]; pPos[i * 3 + 1] = aOut[1]; pPos[i * 3 + 2] = aOut[2];
    pCol[i * 3] = Math.min(1, cv.col[0] + 0.35);
    pCol[i * 3 + 1] = Math.min(1, cv.col[1] + 0.35);
    pCol[i * 3 + 2] = Math.min(1, cv.col[2] + 0.35);
    pulseState.push({ curveIdx: cIdx, t, speed: 0.30 + rnd() * 0.58 });
  }
  pulseGeo = new THREE.BufferGeometry();
  pulseGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pulseGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
  const pulseMat = new THREE.PointsMaterial({
    map: mistBokehTex, size: isMobileView ? 0.028 : 0.036, vertexColors: true, transparent: true, opacity: 0.86,
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
  });
  const pulsePts = new THREE.Points(pulseGeo, pulseMat);
  brainScene.add(pulsePts);

  return { tractGeo, tractMat, pulseMat };
}

// Dynamic organic cubic-Bézier synaptic rewiring fibers (KC -> Pedunculus -> MBON lobe)
const MAX_BEAMS = 120;
const BEAM_SEGS = 12;
const BEAM_STRIDE = BEAM_SEGS * 6; // 12 segments x 2 verts x 3 floats
const beamPos = new Float32Array(MAX_BEAMS * BEAM_STRIDE);
const beamCol = new Float32Array(MAX_BEAMS * BEAM_STRIDE);
const beamLife = new Float32Array(MAX_BEAMS);
const beamBaseCol = new Float32Array(MAX_BEAMS * 3);
let beamWrite = 0;

const beamGeo = new THREE.BufferGeometry();
beamGeo.setAttribute('position', new THREE.BufferAttribute(beamPos, 3));
beamGeo.setAttribute('color', new THREE.BufferAttribute(beamCol, 3));
const beamMat = new THREE.LineBasicMaterial({
  vertexColors: true, transparent: true, opacity: 0.95,
  blending: THREE.AdditiveBlending, depthWrite: false,
});
const brainBeams = new THREE.LineSegments(beamGeo, beamMat);
brainScene.add(brainBeams);

const _bA = [0, 0, 0], _bB = [0, 0, 0];
function spawnRewireBeam(preId, postId, cls) {
  if (!brainXYZ || preId < 0 || postId < 0 || preId >= brainCount || postId >= brainCount) return;
  const k = beamWrite;
  beamWrite = (beamWrite + 1) % MAX_BEAMS;
  const p0 = [brainXYZ[preId * 3], brainXYZ[preId * 3 + 1], brainXYZ[preId * 3 + 2]];
  const p3 = [brainXYZ[postId * 3], brainXYZ[postId * 3 + 1], brainXYZ[postId * 3 + 2]];
  const s = p0[0] < 0 ? 'L' : 'R';
  const ped = anatWaypoints[`ped${s}`];
  // Deterministic tiny per-pair offset so fibers braid cleanly into organic fascicles
  const jx1 = hashPair(preId, postId, 1) * 0.032;
  const jy1 = hashPair(preId, postId, 2) * 0.028;
  const jz1 = hashPair(preId, postId, 3) * 0.028;
  const jx2 = hashPair(preId, postId, 4) * 0.030;
  const jy2 = hashPair(preId, postId, 5) * 0.026;
  const jz2 = hashPair(preId, postId, 6) * 0.026;
  const clsY = cls === 1 ? 0.030 : -0.030;
  const p1 = [
    p0[0] * 0.42 + ped[0] * 0.58 + jx1,
    p0[1] * 0.36 + ped[1] * 0.64 + jy1,
    p0[2] * 0.45 + ped[2] * 0.55 + jz1,
  ];
  const p2 = [
    ped[0] * 0.52 + p3[0] * 0.48 + jx2,
    ped[1] * 0.48 + p3[1] * 0.52 + clsY + jy2,
    ped[2] * 0.38 + p3[2] * 0.62 + jz2,
  ];
  const base = k * BEAM_STRIDE;
  for (let seg = 0; seg < BEAM_SEGS; seg++) {
    const t0 = seg / BEAM_SEGS, t1 = (seg + 1) / BEAM_SEGS;
    evalCubicBezier(p0, p1, p2, p3, t0, _bA);
    evalCubicBezier(p0, p1, p2, p3, t1, _bB);
    const o = base + seg * 6;
    beamPos[o] = _bA[0]; beamPos[o + 1] = _bA[1]; beamPos[o + 2] = _bA[2];
    beamPos[o + 3] = _bB[0]; beamPos[o + 4] = _bB[1]; beamPos[o + 5] = _bB[2];
  }
  // Gold for PAM reward rewiring, electric coral for PPL1 punishment rewiring
  beamBaseCol[k * 3] = 1.0;
  beamBaseCol[k * 3 + 1] = cls === 1 ? 0.80 : 0.30;
  beamBaseCol[k * 3 + 2] = cls === 1 ? 0.16 : 0.48;
  beamLife[k] = 1.0;
  beamGeo.attributes.position.needsUpdate = true;
  if (brainGlowArr) {
    brainGlowArr[preId] = 1.0;
    brainGlowArr[postId] = 1.0;
  }
}

function createBrainShaderMaterial(baseSize, alphaScale = 1.0) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: {
      uBaseSize: { value: baseSize },
      uAlphaScale: { value: alphaScale },
    },
    vertexShader: `
      attribute vec3 aColor;
      attribute float aBaseAlpha;
      attribute float aGlow;
      varying vec3 vColor;
      varying float vAlpha;
      uniform float uBaseSize;
      uniform float uAlphaScale;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        float glowBoost = 1.0 + aGlow * 3.6;
        gl_PointSize = clamp((uBaseSize * glowBoost) / max(0.35, -mvPos.z), 1.0, 18.0);
        vColor = mix(aColor, vec3(1.0, 0.97, 0.85), clamp(aGlow * 0.65, 0.0, 0.82));
        vAlpha = clamp((aBaseAlpha * uAlphaScale) + aGlow * 0.85, 0.0, 0.98);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float core = exp(-d * d * 26.0);
        float halo = smoothstep(0.5, 0.0, d) * 0.16;
        gl_FragColor = vec4(vColor, vAlpha * (core + halo));
      }
    `,
  });
}

fetch('./assets/v783_brain_3d.bin')
  .then((r) => r.arrayBuffer())
  .then((buf) => {
    const dv = new DataView(buf);
    const magic = String.fromCharCode(...new Uint8Array(buf, 0, 8));
    if (!magic.startsWith('FLY3D')) throw new Error('Bad brain magic: ' + magic);
    const N = dv.getUint32(8, true);
    brainCount = N;
    brainXYZ = new Float32Array(buf, 12, N * 3);
    brainGroupIds = new Uint8Array(buf, 12 + N * 12, N);

    const colors = new Float32Array(N * 3);
    const alphas = new Float32Array(N);
    brainGlowArr = new Float32Array(N);

    let sx = 0, sy = 0, sz = 0, sc = 0;
    for (let i = 0; i < N; i++) {
      const g = brainGroupIds[i];
      if (g === 255) { alphas[i] = 0; continue; }
      const col = GROUP_COLORS[g] || GROUP_COLORS[0];
      colors[i * 3] = col[0]; colors[i * 3 + 1] = col[1]; colors[i * 3 + 2] = col[2];
      alphas[i] = g === 0 ? 0.024 : (g >= 9 ? 0.56 : (g >= 3 ? 0.38 : 0.24));
      if (g === 2) kcPool.push(i);
      if (g === 4) { pamMbonPool.push(i); sx += brainXYZ[i*3]; sy += brainXYZ[i*3+1]; sz += brainXYZ[i*3+2]; sc++; }
      if (g === 5) { ppl1MbonPool.push(i); sx += brainXYZ[i*3]; sy += brainXYZ[i*3+1]; sz += brainXYZ[i*3+2]; sc++; }
      if (g === 12) groomPool.push(i);
      if (g === 13) mdnPool.push(i);
    }
    if (sc > 0) mbCenter.set(sx / sc, sy / sc, sz / sc);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(brainXYZ, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aBaseAlpha', new THREE.BufferAttribute(alphas, 1));
    brainGlowAttr = new THREE.BufferAttribute(brainGlowArr, 1);
    geo.setAttribute('aGlow', brainGlowAttr);

    computeAnatomicalWaypoints(brainXYZ, brainGroupIds, N);
    brainShellMat = buildGhostBrainShell(brainXYZ, brainGroupIds, N);

    brainMainMat = createBrainShaderMaterial(isMobileView ? 2.7 : 4.8, isMobileView ? 0.52 : 0.88);
    brainScene.add(new THREE.Points(geo, brainMainMat));
    const web = buildAxonalTractWeb(brainXYZ, brainGroupIds, N);
    brainTractMat = web.tractMat;
    brainPulseMat = web.pulseMat;

    // Synced miniature X-Ray brain + axonal fiber web + pulses + rewiring beams inside the fly's head!
    miniBrainGroup = new THREE.Points(geo, createBrainShaderMaterial(isMobileView ? 2.2 : 2.9, 0.72));
    miniBrainGroup.visible = live.xray;
    miniBeamLines = new THREE.LineSegments(beamGeo, beamMat);
    miniBeamLines.visible = live.xray;
    miniTractLines = new THREE.LineSegments(web.tractGeo, web.tractMat);
    miniTractLines.visible = live.xray;
    miniPulsePts = new THREE.Points(pulseGeo, web.pulseMat);
    miniPulsePts.visible = live.xray;
    if (joints['c_head']) {
      miniBrainGroup.scale.setScalar(0.32); miniBrainGroup.position.set(0.05, 0.08, 0);
      miniBeamLines.scale.setScalar(0.32); miniBeamLines.position.set(0.05, 0.08, 0);
      miniTractLines.scale.setScalar(0.32); miniTractLines.position.set(0.05, 0.08, 0);
      miniPulsePts.scale.setScalar(0.32); miniPulsePts.position.set(0.05, 0.08, 0);
      joints['c_head'].add(miniBrainGroup, miniBeamLines, miniTractLines, miniPulsePts);
    }
  })
  .catch((e) => console.warn('v783_brain_3d.bin missing:', e));

// ============================================================================
// 3. DRAGGABLE LIQUID DROPLETS
// ============================================================================
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
let dragging = 0;

arenaRenderer.domElement.addEventListener('pointerdown', (e) => {
  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, arenaCam);
  const hit = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(floorPlane, hit)) {
    const hitRad = e.pointerType === 'touch' ? 14.5 : 10.5;
    if (Math.hypot(hit.x - plume1.position.x, hit.z - plume1.position.z) < hitRad) { dragging = 1; controls.enabled = false; }
    else if (Math.hypot(hit.x - plume2.position.x, hit.z - plume2.position.z) < hitRad) { dragging = 2; controls.enabled = false; }
  }
});
window.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, arenaCam);
  const hit = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(floorPlane, hit)) {
    const r = Math.hypot(hit.x, hit.z);
    if (r > 54) { hit.x *= 54 / r; hit.z *= 54 / r; }
    if (dragging === 1) {
      plume1.position.set(hit.x, 0, hit.z); live.lh1 = [hit.x, hit.z];
      sendCmd({ cmd: 'move_plume', which: 1, x: hit.x, y: hit.z });
    } else {
      plume2.position.set(hit.x, 0, hit.z); live.lh2 = [hit.x, hit.z];
      sendCmd({ cmd: 'move_plume', which: 2, x: hit.x, y: hit.z });
    }
  }
});
window.addEventListener('pointerup', () => { if (dragging) { dragging = 0; controls.enabled = true; } });
window.addEventListener('pointercancel', () => { if (dragging) { dragging = 0; controls.enabled = true; } });

// ============================================================================
// 4. DUAL-MODE REAL SPIKING ENGINE CLIENT (Native 138K C++17 WS | Browser 8.8K/62K Worker)
// ============================================================================
let ws = null;
let brainWorker = null;
let workerBooted = false;

function sendCmd(obj) {
  if (live.mode === 'live' && ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  } else if (brainWorker) {
    brainWorker.postMessage(obj);
  }
}
function setStatus(txt) { const el = document.getElementById('status-text'); if (el) el.textContent = txt; }

function setModeBadge(mode) {
  live.mode = mode;
  const b = document.getElementById('mode-badge');
  const dl = document.getElementById('download-btn');
  if (mode === 'live') {
    b.className = 'badge badge-live'; b.textContent = '● LIVE 138,639-NEURON C++'; dl.style.display = 'none';
  } else if (mode === 'worker') {
    b.className = 'badge badge-web'; b.textContent = '● LIVE v783 SPIKING (8.8K N • 62K PLASTIC)'; dl.style.display = 'inline-block';
  } else {
    b.className = 'badge badge-connecting'; b.textContent = 'LOADING v783...'; dl.style.display = 'inline-block';
  }
}

function handleTick(m) {
  if (!m || m.type !== 'tick') return;
  Object.assign(live, {
    x: m.x, y: m.y, z: m.z || 0, heading: m.heading, speed: m.speed,
    proboscis: m.proboscis, lh1: m.lh1, lh2: m.lh2,
    wash: m.wash, wash_ms: m.wash_ms,
    sugar_vol: m.sugar_vol ?? 1, meals: m.meals ?? 0,
    feeding: !!m.feeding, flying: !!m.flying,
    energy: m.energy ?? 1, health: m.health ?? 1,
    alive: m.alive !== false, cause: m.cause || '', surv_s: m.surv_s || 0,
    behavior: m.behavior || (m.flying ? 'flight' : (m.feeding ? 'feed' : 'walk')),
    groom_hz: m.groom_hz || 0, mdn_hz: m.mdn_hz || 0,
    dw: m.dw || 0, mem1: m.mem1 ?? 0, mem2: m.mem2 ?? 0,
    mn9: m.mn9, dnaL: m.dnaL, dnaR: m.dnaR,
    pam: m.pam, ppl1: m.ppl1, mbonP: m.mbonP, mbonL: m.mbonL,
    val: m.val, gate: m.gate, drift: m.drift,
    kc: m.kc, sim_ms: m.sim_ms, rt: m.rt,
    cx: m.cx || null,
  });
  if (m.reflex !== undefined && m.reflex !== live.reflexMode) {
    live.reflexMode = m.reflex;
    updateReflexButtons();
  }
  if (live.swapped !== m.swapped) { live.swapped = m.swapped; updatePlumeColors(); }
  if (!dragging) { plume1.position.set(m.lh1[0], 0, m.lh1[1]); plume2.position.set(m.lh2[0], 0, m.lh2[1]); }
  if (brainGlowArr && m.spikes) {
    for (let i = 0; i < m.spikes.length; i++) {
      const id = m.spikes[i];
      if (id >= 0 && id < brainCount) brainGlowArr[id] = 1.0;
    }
    brainGlowAttr.needsUpdate = true;
  }
  if (m.rewired && m.rewired.length) {
    for (let i = 0; i < m.rewired.length; i++) spawnRewireBeam(m.rewired[i][0], m.rewired[i][1], m.rewired[i][2]);
    if (brainGlowAttr) brainGlowAttr.needsUpdate = true;
  }
  onTelemetryTick();
}

function formatDuration(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${m % 60}m`;
  const d = Math.floor(h / 24);
  return `${d}d ${h % 24}h`;
}

function syncGateAndJitterButtons() {
  document.querySelectorAll('#gate-row .seg').forEach((b) => {
    b.classList.toggle('active', b.dataset.gate === live.gateMode);
  });
  document.querySelectorAll('#jitter-row .seg').forEach((b) => {
    b.classList.toggle('active', Math.abs(parseFloat(b.dataset.jitter) - live.jitter) < 0.01);
  });
}

function syncSleepPauseButtons() {
  const pb = document.getElementById('btn-pause');
  const sb = document.getElementById('btn-sleep-save');
  const msb = document.getElementById('mob-btn-sleep');
  if (pb) pb.classList.toggle('active', !!live.paused);
  if (sb) {
    if (!live.alive) {
      sb.classList.remove('active');
      sb.textContent = '↺ Revive Fly First';
    } else {
      sb.classList.toggle('active', !!live.paused);
      sb.textContent = live.paused ? '☀ Wake Fly' : '☾ Sleep & Save Fly';
    }
  }
  if (msb) {
    msb.classList.toggle('active', !!live.paused);
    msb.textContent = live.paused ? '☀ Wake' : '☾ Sleep';
  }
}

function resizeBrainCanvas() {
  const bw = brainWrap.clientWidth;
  const bh = brainWrap.clientHeight;
  if (bw > 10 && bh > 10) {
    brainCam.aspect = bw / bh;
    brainCam.updateProjectionMatrix();
    brainRenderer.setSize(bw, bh);
  }
}

document.body.classList.add('mob-tab-arena');
document.querySelectorAll('#mobile-nav .mob-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.mobTab || 'arena';
    activeMobTab = tab;
    document.body.classList.remove('mob-tab-arena', 'mob-tab-controls', 'mob-tab-brain');
    document.body.classList.add(`mob-tab-${tab}`);
    document.querySelectorAll('#mobile-nav .mob-tab').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    if (tab === 'brain') {
      requestAnimationFrame(() => resizeBrainCanvas());
    }
  });
});

document.getElementById('mob-btn-revive')?.addEventListener('click', () => {
  showDeathCard();
});
document.getElementById('mob-btn-drop')?.addEventListener('click', () => {
  document.getElementById('btn-drop')?.click();
});
document.getElementById('mob-btn-sleep')?.addEventListener('click', () => {
  document.getElementById('btn-sleep-save')?.click();
});

function bootBrowserWorker() {
  if (workerBooted) return;
  workerBooted = true;
  setModeBadge('connecting');
  setStatus('Loading real FlyWire v783 sub-connectome (3.63 MB, 8,874 neurons, 62,261 plastic synapses)...');
  brainWorker = new Worker(new URL('./brainWorker.js', import.meta.url), { type: 'module' });
  brainWorker.onmessage = (ev) => {
    const m = ev.data;
    if (!m) return;
    if (m.type === 'ready') {
      setModeBadge('worker');
      if (m.restored) {
        live.gateMode = m.gateMode || live.gateMode;
        live.jitter = Number.isFinite(m.jitterFrac) ? m.jitterFrac : live.jitter;
        live.alive = m.alive !== false;
        live.cause = m.cause || '';
        live.surv_s = Number.isFinite(m.surv_s) ? m.surv_s : live.surv_s;
        live.meals = m.meals ?? 0;
        if (Number.isFinite(m.energy)) live.energy = m.energy;
        if (Number.isFinite(m.health)) live.health = m.health;
        prevAlive = live.alive;
        prevMeals = live.meals;
        document.body.classList.toggle('fly-dead', !live.alive);
        syncGateAndJitterButtons();
        syncSleepPauseButtons();
        if (live.alive) {
          document.getElementById('death-overlay').classList.add('hidden');
          const m1 = (m.mem1 ?? 0) >= 0 ? `+${(m.mem1 ?? 0).toFixed(2)}` : (m.mem1 ?? 0).toFixed(2);
          const m2 = (m.mem2 ?? 0) >= 0 ? `+${(m.mem2 ?? 0).toFixed(2)}` : (m.mem2 ?? 0).toFixed(2);
          setStatus(
            `☀ Woke your saved fly after ${formatDuration(m.sleptSec)} asleep — restored 62,261 KC→MBON weights ` +
            `(ΔL2=${(m.drift ?? 0).toFixed(3)}, ${m.meals ?? 0} meals, Odor1 ${m1}, Odor2 ${m2})!`
          );
        } else {
          showDeathCard();
          setStatus(
            `Saved fly was deceased (${live.cause || 'starvation'}) — tap Revive (Keep Brain) or Spawn New Fly!`
          );
        }
      } else {
        setStatus(`Live FlyWire v783 ${m.cxReady ? 'v3.0 CX+MB+Sleep' : 'v2.2'} spiking in browser (${m.nNeurons.toLocaleString()} neurons, ${m.nPlastic.toLocaleString()} real plastic KC→MBON edges, zero backprop)!`);
        // Sync current UI gate/jitter toggles into freshly booted worker
        brainWorker.postMessage({ cmd: 'set_gate', mode: live.gateMode });
        brainWorker.postMessage({ cmd: 'set_jitter', value: live.jitter });
      }
      if (m.cxReady) {
        const mb = document.getElementById('mode-badge');
        if (mb) mb.textContent = `● LIVE v783 v3.0 (${(m.nNeurons / 1000).toFixed(1)}K N • CX+MB)`;
      }
    } else if (m.type === 'tick') {
      handleTick(m);
    } else if (m.type === 'sleep_progress') {
      if (brainGlowArr && m.spikes) {
        for (let i = 0; i < m.spikes.length; i++) {
          const id = m.spikes[i];
          if (id >= 0 && id < brainCount) brainGlowArr[id] = 1.0;
        }
        brainGlowAttr.needsUpdate = true;
      }
      if (m.rewired && m.rewired.length) {
        for (let i = 0; i < m.rewired.length; i++) spawnRewireBeam(m.rewired[i][0], m.rewired[i][1], m.rewired[i][2]);
        if (brainGlowAttr) brainGlowAttr.needsUpdate = true;
      }
      const dpEl = document.getElementById('cx-dpm');
      const m11El = document.getElementById('cx-m11');
      if (dpEl) dpEl.textContent = `${m.dpmHz.toFixed(0)} Hz`;
      if (m11El) m11El.textContent = `${m.mbon11Hz.toFixed(0)} Hz`;
      if (m.lobeMem) {
        const lm = m.lobeMem;
        const f = (x) => `${x >= 0 ? '+' : ''}${x.toFixed(2)}`;
        const lg = document.getElementById('lobe-g');
        const la = document.getElementById('lobe-ab');
        if (lg) lg.textContent = `${f(lm.g1)} / ${f(lm.g2)}`;
        if (la) la.textContent = `${f(lm.ab1)} / ${f(lm.ab2)}`;
      }
      const lb = document.getElementById('learning-banner');
      const lt = document.getElementById('learning-text');
      if (lb && lt) {
        lb.className = 'learning-banner state-learning';
        lt.textContent = `☾ OFFLINE REPLAY ${m.pct}% — ${m.phase} (DPM ${m.dpmHz.toFixed(0)} Hz • MB11 ${m.mbon11Hz.toFixed(0)} Hz • weights frozen)`;
      }
      setStatus(`☾ Offline replay ${m.pct}% — ${m.phase} (DPM ${m.dpmHz.toFixed(0)} Hz • MB11 ${m.mbon11Hz.toFixed(0)} Hz • weights frozen)`);
    } else if (m.type === 'sleep_cancelled') {
      live.paused = false;
      syncSleepPauseButtons();
      setStatus('☀ Sleep replay interrupted — fly is awake again.');
    } else if (m.type === 'saved') {
      if (m.sleepPause) {
        live.paused = true;
        syncSleepPauseButtons();
        if (m.replay && m.replay.ran) {
          const r = m.replay;
          const f = (x) => `${x >= 0 ? '+' : ''}${x.toFixed(2)}`;
          if (r.lobeMem) {
            const lm = r.lobeMem;
            const lg = document.getElementById('lobe-g');
            const la = document.getElementById('lobe-ab');
            if (lg) lg.textContent = `${f(lm.g1)} / ${f(lm.g2)}`;
            if (la) la.textContent = `${f(lm.ab1)} / ${f(lm.ab2)}`;
          }
          const lb = document.getElementById('learning-banner');
          const lt = document.getElementById('learning-text');
          if (lb && lt) {
            lb.className = 'learning-banner state-idle';
            lt.textContent = `☾ ASLEEP & SAVED — DPM ${r.dpmHz.toFixed(0)} Hz, MB11 ${r.mbon11Hz.toFixed(0)} Hz (62,261 weights preserved)`;
          }
          setStatus(
            `☾ Offline replay complete & saved — DPM ${r.dpmHz.toFixed(0)} Hz, MB11 O1/O2 ${r.m11Odor1Hz.toFixed(0)}/${r.m11Odor2Hz.toFixed(0)} Hz (62,261 weights saved; connectome-routed γ→α/β transfer is Arc 4).`
          );
        } else {
          setStatus(
            `☾ Fly saved & sleeping in browser storage — close tab anytime, it will wake right here! ` +
            `(ΔL2=${(m.drift ?? 0).toFixed(3)}, ${m.meals ?? 0} meals)`
          );
        }
      } else {
        setStatus(`💾 Saved fly brain to browser storage (ΔL2=${(m.drift ?? 0).toFixed(3)}, ${m.meals ?? 0} meals).`);
      }
    } else if (m.type === 'save_error') {
      setStatus('Could not save fly brain: ' + m.message);
    } else if (m.type === 'export_data') {
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const blob = new Blob([m.buffer], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `fly_brain_${stamp}.fly`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatus(`⬇ Exported ${(blob.size / 1024).toFixed(1)} KB .fly brain (ΔL2=${(m.drift ?? 0).toFixed(3)}, ${m.meals ?? 0} meals).`);
    } else if (m.type === 'imported') {
      live.gateMode = m.gateMode || live.gateMode;
      live.jitter = Number.isFinite(m.jitterFrac) ? m.jitterFrac : live.jitter;
      live.alive = m.alive !== false;
      live.cause = m.cause || '';
      live.surv_s = Number.isFinite(m.surv_s) ? m.surv_s : live.surv_s;
      live.meals = m.meals ?? 0;
      if (Number.isFinite(m.energy)) live.energy = m.energy;
      if (Number.isFinite(m.health)) live.health = m.health;
      live.paused = false;
      prevAlive = live.alive;
      prevMeals = live.meals;
      trailCount = 0; trailGeo.setDrawRange(0, 0);
      document.body.classList.toggle('fly-dead', !live.alive);
      syncGateAndJitterButtons();
      syncSleepPauseButtons();
      if (live.alive) {
        document.getElementById('death-overlay').classList.add('hidden');
        setStatus(`⬆ Loaded .fly brain (62,261 KC→MBON weights, ΔL2=${(m.drift ?? 0).toFixed(3)}, ${m.meals ?? 0} meals)!`);
      } else {
        showDeathCard();
        setStatus(`⬆ Loaded deceased .fly snapshot — tap Revive (Keep Brain) or Spawn New Fly!`);
      }
    } else if (m.type === 'import_error') {
      setStatus('⚠ ' + m.message);
    } else if (m.type === 'error') {
      console.error('Brain worker error:', m.message);
      setStatus('Failed to load v783 sub-connectome: ' + m.message);
    }
  };
  const subUrl = new URL('./assets/v783_subconnectome_v3.bin', window.location.href).href;
  const fallbackUrl = new URL('./assets/v783_subconnectome.bin', window.location.href).href;
  brainWorker.postMessage({ cmd: 'init', url: subUrl, fallbackUrl });
}

function tryConnectWS() {
  const isLocal = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
  if (!isLocal) { bootBrowserWorker(); return; }
  try {
    ws = new WebSocket(`ws://${location.host}/ws`);
    const t = setTimeout(() => { if (live.mode !== 'live') bootBrowserWorker(); }, 1200);
    ws.onopen = () => {
      clearTimeout(t); setModeBadge('live');
      setStatus('Live 138,639-neuron C++17 engine connected (closed MBON→Steering loop + 1.5s phasic Bitter PPL1!).');
    };
    ws.onmessage = (ev) => { handleTick(JSON.parse(ev.data)); };
    ws.onclose = () => { if (live.mode === 'live') bootBrowserWorker(); };
    ws.onerror = () => { if (live.mode !== 'live') { clearTimeout(t); bootBrowserWorker(); } };
  } catch { bootBrowserWorker(); }
}
tryConnectWS();

function onTelemetryTick() {
  // Audio cues
  if (live.meals > prevMeals) { playTone(880, 0.18, 0.06, 'sine', 1320); }
  prevMeals = live.meals;
  if (live.flying && !prevFlying) playTone(180, 0.08, 0.03, 'triangle', 260);
  prevFlying = live.flying;
  if (buzzGain && audioCtx) buzzGain.gain.setTargetAtTime((soundOn && live.flying && live.alive) ? 0.025 : 0.0, audioCtx.currentTime, 0.04);
  document.body.classList.toggle('fly-dead', !live.alive);
  if (!live.alive && prevAlive) {
    playTone(440, 0.9, 0.07, 'sine', 220);
    syncSleepPauseButtons();
    showDeathCard();
  }
  prevAlive = live.alive;

  // Vitals HUD
  const ep = Math.round(live.energy * 100), hp = Math.round(live.health * 100);
  document.getElementById('v-energy-txt').textContent = `${ep}%`;
  document.getElementById('v-energy-fill').style.width = `${ep}%`;
  document.getElementById('v-health-txt').textContent = `${hp}%`;
  document.getElementById('v-health-fill').style.width = `${hp}%`;
  document.getElementById('v-meals').textContent = String(live.meals);
  document.getElementById('v-surv').textContent = `${live.surv_s.toFixed(1)}s`;
  const behMap = {
    walk: 'WALKING',
    pause: 'ALERT PAUSE',
    feed: 'DRINKING SUGAR',
    groom_head: 'GROOMING FACE (JO→DNx)',
    groom_wings: 'GROOMING WINGS',
    retreat: 'MOONWALKER (MDN)',
    flight: 'BUZZ FLIGHT (DNp01)',
    dead: 'DEAD • 0 Hz',
  };
  const bb = document.getElementById('beh-badge');
  if (bb) {
    const bKey = live.alive ? live.behavior : 'dead';
    bb.className = `beh-badge beh-${bKey}`;
    bb.textContent = behMap[bKey] || bKey.toUpperCase();
  }

  // Live plasticity indicator
  const lb = document.getElementById('learning-banner');
  const lt = document.getElementById('learning-text');
  if (!live.alive) {
    lb.className = 'learning-banner state-dead';
    lt.textContent = 'NEURAL FLATLINE — 0.0 Hz (All drives stopped)';
  } else if (live.dw > 0.04) {
    lb.className = 'learning-banner state-learning';
    lt.textContent = `⚡ LEARNING ACTIVE — Rewiring KC→MBON (|Δw|=${live.dw.toFixed(2)})`;
  } else if (live.wash) {
    lb.className = 'learning-banner state-idle';
    lt.textContent = `🔒 GATE LOCKED — Blocking 41% wash noise (${Math.round(live.gate * 100)}% open)`;
  } else {
    lb.className = 'learning-banner state-idle';
    lt.textContent = live.feeding ? '● DRINKING SUGAR — Firing phasic PAM reward' : 'GATE LOCKED — waiting for surprise burst';
  }

  pushHist('val', live.val); pushHist('dna', live.dnaL - live.dnaR);
  pushHist('mn9', live.mn9); pushHist('gate', live.gate * 100);
  pushHist('drift', live.drift); pushHist('dw', live.dw);
  if (live.alive) pushTrail(live.x, live.y, 0.55 + live.z);

  document.getElementById('m-val').textContent = (live.val >= 0 ? '+' : '') + live.val.toFixed(2);
  document.getElementById('m-dna').textContent = `${(live.dnaL - live.dnaR >= 0 ? '+' : '')}${(live.dnaL - live.dnaR).toFixed(1)} Hz`;
  document.getElementById('m-mn9').textContent = `${live.mn9.toFixed(1)} Hz`;
  document.getElementById('m-gate').textContent = `${Math.round(live.gate * 100)}%`;
  document.getElementById('m-drift').textContent = live.drift.toFixed(3);
  document.getElementById('m-dw').textContent = live.dw.toFixed(2);
  document.getElementById('kc-pill').textContent = `KCs: ${live.kc}`;
  document.getElementById('rt-badge').textContent = `${live.rt.toFixed(2)}× RT`;
  document.getElementById('sim-clock').textContent = `t = ${(live.sim_ms / 1000).toFixed(2)} s`;

  // Diverging Learned Odor Memory bars (live fractional weights from 62,261 KC->MBON edges!)
  const updateMemBar = (idPrefix, val) => {
    const v = Math.max(-1, Math.min(1, val || 0));
    const fill = document.getElementById(`${idPrefix}-fill`);
    const txt = document.getElementById(`${idPrefix}-val`);
    if (fill) {
      const w = Math.abs(v) * 50;
      fill.style.left = v >= 0 ? '50%' : `${50 - w}%`;
      fill.style.width = `${w}%`;
      fill.style.background = v >= 0 ? 'linear-gradient(90deg, #10b981, #34d399)' : 'linear-gradient(90deg, #fb7185, #f43f5e)';
    }
    if (txt) txt.textContent = (v >= 0 ? '+' : '') + v.toFixed(2);
  };
  updateMemBar('mem1', live.mem1);
  updateMemBar('mem2', live.mem2);
  if (live.cx) {
    drawCxCompass(live.cx);
    const fbEl = document.getElementById('cx-fb1h');
    const dpEl = document.getElementById('cx-dpm');
    const m11El = document.getElementById('cx-m11');
    const cueEl = document.getElementById('cx-cue');
    if (fbEl) fbEl.textContent = `${live.cx.fb1hHz.toFixed(0)} Hz`;
    if (dpEl) dpEl.textContent = `${live.cx.dpmHz.toFixed(0)} Hz`;
    if (m11El) m11El.textContent = `${live.cx.mbon11Hz.toFixed(0)} Hz`;
    if (cueEl) cueEl.textContent = `CUE ${Math.round(live.cx.compassOffsetDeg || 0)}°`;
    if (live.cx.lobeMem) {
      const lm = live.cx.lobeMem;
      const lg = document.getElementById('lobe-g');
      const la = document.getElementById('lobe-ab');
      const f = (x) => `${x >= 0 ? '+' : ''}${x.toFixed(2)}`;
      if (lg) lg.textContent = `${f(lm.g1)} / ${f(lm.g2)}`;
      if (la) la.textContent = `${f(lm.ab1)} / ${f(lm.ab2)}`;
    }
  }

  const wb = document.getElementById('btn-wash');
  if (wb) {
    wb.classList.toggle('active', !!live.wash);
    wb.textContent = live.wash ? `≈ Wash ${(Math.max(0, live.wash_ms) / 1000).toFixed(1)}s` : '≈ 5s Wash (41%)';
  }
  drawSpark('sp-val', hist.val, '#fbbf24', -0.8, 0.8);
  drawSpark('sp-dna', hist.dna, '#f97316', -80, 80);
  drawSpark('sp-mn9', hist.mn9, '#34d399', 0, 140);
  drawSpark('sp-gate', hist.gate, '#38bdf8', 0, 100);
  drawSpark('sp-drift', hist.drift, '#fb7185', 0, 0.35);
  drawSpark('sp-dw', hist.dw, '#fde047', 0, 1.0);
}

function drawCxCompass(cx) {
  const c = document.getElementById('cx-compass');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height, ox = w / 2, oy = h / 2, R = w * 0.40;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148,163,184,0.28)';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(ox, oy, R, 0, Math.PI * 2); ctx.stroke();

  const maxE = Math.max(20, ...(cx.epgHz || [0]));
  const maxF = Math.max(20, ...(cx.fc2Hz || [0]));
  for (let col = 0; col < 8; col++) {
    const a = (col * 45 - 90) * Math.PI / 180;
    const ex = ox + Math.cos(a) * R;
    const ey = oy + Math.sin(a) * R;
    const ev = (cx.epgHz?.[col] || 0) / maxE;
    const fv = (cx.fc2Hz?.[col] || 0) / maxF;
    ctx.fillStyle = `rgba(56,189,248,${0.18 + ev * 0.82})`;
    ctx.beginPath(); ctx.arc(ex, ey, 3.0 + ev * 3.8, 0, Math.PI * 2); ctx.fill();
    if (fv > 0.08) {
      ctx.strokeStyle = `rgba(251,191,36,${0.25 + fv * 0.75})`;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(ex, ey, 5.2 + fv * 3.5, 0, Math.PI * 2); ctx.stroke();
    }
  }
  if (cx.epgR > 0.08) {
    const ea = ((cx.epgDeg || 0) - 90) * Math.PI / 180;
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(ox, oy);
    ctx.lineTo(ox + Math.cos(ea) * (R * 0.82), oy + Math.sin(ea) * (R * 0.82)); ctx.stroke();
  }
  if ((cx.goalStrength || 0) > 0.05 && cx.fc2R > 0.08) {
    const fa = ((cx.fc2Deg || 0) - 90) * Math.PI / 180;
    ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(ox, oy);
    ctx.lineTo(ox + Math.cos(fa) * (R * 0.72), oy + Math.sin(fa) * (R * 0.72)); ctx.stroke();
  }
}

function showDeathCard() {
  document.getElementById('dc-cause').textContent =
    live.cause === 'poison'
      ? 'Cause: Bitter Poisoning (wiring jitter broke MN9_L block!)'
      : 'Cause: Starvation (Energy depleted)';
  document.getElementById('dc-surv').textContent = `${live.surv_s.toFixed(1)} s`;
  document.getElementById('dc-meals').textContent = String(live.meals);
  document.getElementById('dc-gate').textContent = live.gateMode;
  document.getElementById('death-overlay').classList.remove('hidden');
}

// ============================================================================
// 5. CONTROLS
// ============================================================================
document.querySelectorAll('#gate-row .seg').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#gate-row .seg').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    live.gateMode = btn.dataset.gate;
    sendCmd({ cmd: 'set_gate', mode: live.gateMode });
    setStatus(`Plasticity gate switched to: ${btn.textContent}.`);
  });
});

document.querySelectorAll('#jitter-row .seg').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#jitter-row .seg').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    live.jitter = parseFloat(btn.dataset.jitter);
    sendCmd({ cmd: 'set_jitter', value: live.jitter });
    setStatus(live.jitter >= 0.29
      ? '±30% whole-brain jitter active — Bitter suppression drops to ~63%, fly can now be poisoned!'
      : `Wiring jitter set to ±${Math.round(live.jitter * 100)}% across all 15.05M edges.`);
  });
});

document.getElementById('btn-drop').addEventListener('click', () => {
  sendCmd({ cmd: 'drop_sugar' });
  setStatus('Fresh 100% Sugar droplet placed — watch the fly sniff, stop, and drink it!');
});

document.getElementById('btn-groom').addEventListener('click', () => {
  if (!live.alive || live.flying) return;
  sendCmd({ cmd: 'trigger_groom' });
  setStatus('Grooming triggered! Stimulating real JO-C/E mechanosensory neurons.');
});

document.getElementById('btn-flight').addEventListener('click', () => {
  sendCmd({ cmd: 'buzz_flight' });
  setStatus('Short Drosophila buzz-flight hop triggered!');
});

document.getElementById('btn-swap').addEventListener('click', () => {
  live.swapped = !live.swapped; updatePlumeColors(); sendCmd({ cmd: 'swap_rules' });
  setStatus(live.swapped ? 'Rules SWAPPED! Emerald & Coral swapped roles — watch rewiring beams flare!' : 'Rules restored.');
});

document.getElementById('btn-rotate-cue')?.addEventListener('click', () => {
  sendCmd({ cmd: 'rotate_cue' });
  setStatus('Visual landmark cue rotated 180° — watch the live EPG heading & FC2 goal compass swing!');
});

document.getElementById('btn-wash').addEventListener('click', () => {
  if (live.wash) {
    live.wash = false; live.wash_ms = 0;
    setStatus('5s distractor wash turned OFF.');
  } else {
    live.wash = true; live.wash_ms = 5000;
    setStatus('5-second 41%-overlap distractor wash — compare Local Per-MBON vs No Gate!');
  }
  sendCmd({ cmd: 'trigger_wash' });
  const wb = document.getElementById('btn-wash');
  wb.classList.toggle('active', live.wash);
  wb.textContent = live.wash ? `≈ Wash ${(live.wash_ms / 1000).toFixed(1)}s` : '≈ 5s Wash (41%)';
});

function updateReflexButtons() {
  document.getElementById('btn-sugar').classList.toggle('active', live.reflexMode === 1);
  document.getElementById('btn-both').classList.toggle('active', live.reflexMode === 3);
}
function triggerTimedReflex(mode, msg) {
  if (live.reflexMode === mode) {
    live.reflexMode = 0; live.reflexTimer = 0;
    setStatus('Lab reflex probe stopped.');
  } else {
    live.reflexMode = mode; live.reflexTimer = 2000;
    setStatus(msg);
  }
  updateReflexButtons();
  sendCmd({ cmd: 'set_reflex', mode: live.reflexMode });
}
document.getElementById('btn-sugar').addEventListener('click', () =>
  triggerTimedReflex(1, '2s Sugar Pipette → MN9_L spikes & tongue extends (auto-releases after 2s)!'));
document.getElementById('btn-both').addEventListener('click', () =>
  triggerTimedReflex(3, '2s Sugar + Bitter → Innate Bitter circuit blocks MN9_L (~96–98%!).'));

document.getElementById('btn-xray').addEventListener('click', (e) => {
  live.xray = !live.xray; e.currentTarget.classList.toggle('active', live.xray);
  headMeshes.forEach((m) => {
    m.material.transparent = live.xray;
    m.material.opacity = live.xray ? 0.22 : 1.0;
    m.material.depthWrite = !live.xray;
  });
  if (miniBrainGroup) miniBrainGroup.visible = live.xray;
  if (miniBeamLines) miniBeamLines.visible = live.xray;
  if (miniTractLines) miniTractLines.visible = live.xray;
  if (miniPulsePts) miniPulsePts.visible = live.xray;
  setStatus(live.xray ? 'X-Ray Head View ON — rock-steady camera showing live rewiring beams inside the head!' : 'X-Ray Head View OFF.');
});

document.getElementById('btn-expand-brain')?.addEventListener('click', (e) => {
  const panel = document.querySelector('.brain-panel');
  if (!panel) return;
  const expanded = panel.classList.toggle('expanded');
  e.currentTarget.classList.toggle('active', expanded);
  e.currentTarget.textContent = expanded ? '⤡ Dock' : '⤢ Expand';
  resizeBrainCanvas();
  requestAnimationFrame(() => resizeBrainCanvas());
  setTimeout(() => resizeBrainCanvas(), 210);
});

document.getElementById('btn-zoom-mb').addEventListener('click', (e) => {
  live.zoomMB = !live.zoomMB; e.currentTarget.classList.toggle('active', live.zoomMB);
  e.currentTarget.textContent = live.zoomMB ? 'Whole Brain' : 'Zoom MB';
  document.getElementById('mb-labels').classList.toggle('hidden', !live.zoomMB);
  brainCtrl.autoRotate = !live.zoomMB;
});

document.getElementById('btn-pause').addEventListener('click', () => {
  live.paused = !live.paused;
  syncSleepPauseButtons();
  sendCmd({ cmd: 'toggle_pause' });
});

document.getElementById('btn-sleep-save').addEventListener('click', () => {
  if (!live.alive) {
    showDeathCard();
    return;
  }
  if (live.mode !== 'worker' || !brainWorker) {
    setStatus('Browser auto-save & .fly files run in Browser Worker mode (GitHub Pages).');
    return;
  }
  if (!live.paused) {
    live.paused = true;
    syncSleepPauseButtons();
    brainWorker.postMessage({ cmd: 'save_now', sleepPause: true });
  } else {
    live.paused = false;
    syncSleepPauseButtons();
    brainWorker.postMessage({ cmd: 'toggle_pause' });
    setStatus('☀ Fly is awake and exploring again!');
  }
});

document.getElementById('btn-export-fly').addEventListener('click', () => {
  if (live.mode !== 'worker' || !brainWorker) {
    setStatus('Browser auto-save & .fly files run in Browser Worker mode (GitHub Pages).');
    return;
  }
  brainWorker.postMessage({ cmd: 'export_brain' });
});

const importInput = document.getElementById('input-import-fly');
document.getElementById('btn-import-fly').addEventListener('click', () => {
  if (live.mode !== 'worker' || !brainWorker) {
    setStatus('Browser auto-save & .fly files run in Browser Worker mode (GitHub Pages).');
    return;
  }
  importInput.click();
});
importInput.addEventListener('change', async () => {
  const file = importInput.files && importInput.files[0];
  if (!file || !brainWorker) return;
  try {
    const buffer = await file.arrayBuffer();
    brainWorker.postMessage({ cmd: 'import_brain', buffer }, [buffer]);
  } catch (err) {
    setStatus('⚠ Could not read .fly file: ' + String(err));
  } finally {
    importInput.value = '';
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden' && brainWorker && live.mode === 'worker') {
    brainWorker.postMessage({ cmd: 'save_now', silent: true });
  }
});
window.addEventListener('pagehide', () => {
  if (brainWorker && live.mode === 'worker') {
    brainWorker.postMessage({ cmd: 'save_now', silent: true });
  }
});

function doRevive() {
  document.getElementById('death-overlay').classList.add('hidden');
  document.body.classList.remove('fly-dead');
  Object.assign(live, { x: 0, y: 0, z: 0, heading: 0, drift: 0, mem1: 0, mem2: 0, sim_ms: 0, sugar_vol: 1, meals: 0, energy: 1, health: 1, alive: true, cause: '', surv_s: 0, flying: false, feeding: false, swapped: false, wash: false, reflexMode: 0, paused: false });
  prevAlive = true; prevMeals = 0; trailCount = 0; trailGeo.setDrawRange(0, 0);
  syncSleepPauseButtons();
  updatePlumeColors(); sendCmd({ cmd: 'revive' });
  setStatus('New fly spawned with fresh FlyWire v783 weights!');
}
function doReviveKeep() {
  document.getElementById('death-overlay').classList.add('hidden');
  document.body.classList.remove('fly-dead');
  Object.assign(live, { x: 0, y: 0, z: 0, heading: 0, sugar_vol: 1, energy: 1, health: 1, alive: true, cause: '', flying: false, feeding: false, wash: false, reflexMode: 0, paused: false });
  prevAlive = true; trailCount = 0; trailGeo.setDrawRange(0, 0);
  syncSleepPauseButtons();
  sendCmd({ cmd: 'revive_keep_brain' });
  setStatus(`Fly revived with its learned brain intact (ΔL2=${live.drift.toFixed(3)}, ${live.meals} meals)!`);
}
document.getElementById('btn-reset').addEventListener('click', doRevive);
document.getElementById('btn-revive').addEventListener('click', doRevive);
document.getElementById('btn-revive-keep')?.addEventListener('click', doReviveKeep);
document.getElementById('btn-death-dismiss')?.addEventListener('click', () => {
  document.getElementById('death-overlay').classList.add('hidden');
});

// ============================================================================
// 6. PROCEDURAL ANIMATION (Tripod Gait, Feeding, Buzz Flight, Death Curl!)
// ============================================================================
const qTmp = new THREE.Quaternion();
const eTmp = new THREE.Euler();
const clock = new THREE.Clock();
let walkPhase = 0;
let visX = 0, visY = 0, visZ = 0, visHeading = 0, deathBlend = 0, flightBlend = 0;
const tmpCamTarget = new THREE.Vector3();
const tmpCamPos = new THREE.Vector3();
const brainGoalPos = new THREE.Vector3();
const brainGoalTarget = new THREE.Vector3();

function applyJointDelta(name, rx, ry, rz) {
  const j = joints[name], rq = restQuats[name];
  if (!j || !rq) return;
  eTmp.set(rx, ry, rz);
  qTmp.setFromEuler(eTmp);
  j.quaternion.copy(rq).multiply(qTmp);
}

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);

  // Smooth position/altitude/heading interpolation
  const k = 1 - Math.exp(-8.5 * dt);
  visX += (live.x - visX) * k;
  visY += (live.y - visY) * k;
  visZ += (live.z - visZ) * k;
  const dh = Math.atan2(Math.sin(live.heading - visHeading), Math.cos(live.heading - visHeading));
  visHeading += dh * k;

  deathBlend += ((live.alive ? 0 : 1) - deathBlend) * Math.min(1, dt * 3.0);
  flightBlend += ((live.flying && live.alive ? 1 : 0) - flightBlend) * Math.min(1, dt * 8.0);

  // Fly root transform (authentic thorax pitch on grooming, vertical bob on walking, roll on death!)
  const walkingNow = live.alive && !live.paused && !live.flying && (live.behavior === 'walk' || live.behavior === 'retreat');
  const bob = walkingNow ? Math.abs(Math.sin(walkPhase)) * 0.14 : 0.0;
  const targetPitch = !live.alive ? 0.25 : (live.behavior === 'groom_head' ? 0.14 : (live.behavior === 'groom_wings' ? -0.14 : 0.0));
  flyRoot.position.set(visX, visZ + bob + deathBlend * 2.2, visY);
  flyRoot.rotation.set(deathBlend * 0.25, -visHeading, deathBlend * 2.25 + targetPitch);

  // Always sync visible droplet meshes to live coordinates (fixes stranded drop in Web Demo Mode!)
  if (!dragging) {
    plume1.position.set(live.lh1[0], 0, live.lh1[1]);
    plume2.position.set(live.lh2[0], 0, live.lh2[1]);
  }

  // Consumable Sugar droplet smoothly shrinks as fly drinks!
  const sugPlume = live.swapped ? plume2 : plume1;
  const bitPlume = live.swapped ? plume1 : plume2;
  const sv = Math.max(0.0, live.sugar_vol);
  sugPlume.userData.drop.visible = sv > 0.02;
  sugPlume.userData.drop.scale.setScalar(0.15 + sv * 0.85);
  sugPlume.userData.disc.material.opacity = 0.12 + sv * 0.88;
  sugPlume.userData.mist.visible = sv > 0.05;
  bitPlume.userData.drop.visible = true;
  bitPlume.userData.drop.scale.setScalar(1.0);
  bitPlume.userData.disc.material.opacity = 0.9;
  bitPlume.userData.mist.visible = true;

  // Animate soft rising Gaussian bokeh aroma wisps with gentle lateral swirl
  const mistNow = performance.now() * 0.001;
  for (const p of [plume1, plume2]) {
    const attr = p.userData.mist.geometry.attributes.position;
    const arr = attr.array;
    const { vel, baseX, baseZ, phase } = p.userData.mist.userData;
    for (let i = 0; i < vel.length; i++) {
      let y = arr[i * 3 + 1] + vel[i] * dt;
      if (y > 12.2) y = 0.4;
      const sway = Math.sin(mistNow * 1.15 + phase[i] + y * 0.25) * 1.25;
      arr[i * 3] = baseX[i] + sway;
      arr[i * 3 + 1] = y;
      arr[i * 3 + 2] = baseZ[i] + Math.cos(mistNow * 0.85 + phase[i] + y * 0.2) * 0.95;
    }
    attr.needsUpdate = true;
  }

  // Rock-steady X-Ray camera (fixed world azimuth — NEVER spins!)
  if (live.xray) {
    const camAz = 0.65;
    tmpCamTarget.set(visX, 4.1 + visZ, visY);
    tmpCamPos.set(visX + Math.cos(camAz) * 15.0, 7.6 + visZ, visY + Math.sin(camAz) * 15.0);
    controls.target.lerp(tmpCamTarget, 0.08);
    arenaCam.position.lerp(tmpCamPos, 0.08);
  }
  controls.update();

  // Authentic Drosophila Hexapod Biomechanics:
  //   walk / retreat (Moonwalker reverse), pause (alert stance), feed,
  //   groom_head (forelegs raised to face/antennae @ 7 Hz), groom_wings (hind legs sweeping wings @ 6 Hz),
  //   flight (tucked), dead (curled inward)
  const nowS = performance.now() * 0.001;
  if (live.alive && !live.paused && !live.flying) {
    if (live.behavior === 'walk') walkPhase += dt * (Math.max(9.0, Math.abs(live.speed)) * 2.2);
    else if (live.behavior === 'retreat') walkPhase -= dt * 26.0; // rapid Moonwalker backward scramble!
  }
  const tA = Math.sin(walkPhase), tB = Math.sin(walkPhase + Math.PI);
  const sA = Math.max(0, Math.cos(walkPhase)), sB = Math.max(0, Math.cos(walkPhase + Math.PI));
  const curl = deathBlend * 0.95 + flightBlend * 0.42;

  if (!live.alive || live.flying) {
    for (const [leg, sgn] of [['lf', 1], ['rm', -1], ['lh', 1], ['rf', -1], ['lm', 1], ['rh', -1]]) {
      applyJointDelta(`${leg}_coxa`, 0, 0, sgn * curl * 0.18);
      applyJointDelta(`${leg}_trochanterfemur`, 0, -curl * 0.65, 0);
      applyJointDelta(`${leg}_tibia`, 0, curl * 1.18, 0);
      applyJointDelta(`${leg}_tarsus1`, 0, curl * 0.45, 0);
    }
    applyJointDelta('c_head', 0, 0, 0);
  } else if (live.behavior === 'groom_head') {
    // Anatomically solved FK: knees cleanly outside compound eyes, foretarsi sweeping face & antennae (~7 Hz)
    const scrub = Math.sin(nowS * 44.0);
    const sweep = Math.cos(nowS * 22.0);
    for (const [leg, sgn] of [['lf', 1], ['rf', -1]]) {
      applyJointDelta(`${leg}_coxa`, 0.0, -0.45 * sgn, 0.55 + sweep * 0.10);
      applyJointDelta(`${leg}_trochanterfemur`, 0, 0, 0.25 + scrub * 0.12);
      applyJointDelta(`${leg}_tibia`, -0.33 * sgn, 0, -0.15 + scrub * 0.28);
      applyJointDelta(`${leg}_tarsus1`, 0, 0, -0.65 - scrub * 0.20);
    }
    // Middle & hind legs brace stably on the glass
    for (const leg of ['lm', 'rm', 'lh', 'rh']) {
      applyJointDelta(`${leg}_coxa`, 0, 0, 0);
      applyJointDelta(`${leg}_trochanterfemur`, 0, 0, 0);
      applyJointDelta(`${leg}_tibia`, 0, 0, 0);
      applyJointDelta(`${leg}_tarsus1`, 0, 0, 0);
    }
    // Head dips gently forward to meet front tarsi
    applyJointDelta('c_head', 0, Math.sin(nowS * 11.0) * 0.06, -0.18 + Math.sin(nowS * 22.0) * 0.06);
  } else if (live.behavior === 'groom_wings') {
    // Brace front + middle legs; raise BOTH hind legs to sweep wings & abdomen (~6 Hz)
    const stroke = Math.sin(nowS * 38.0);
    for (const leg of ['lf', 'rf', 'lm', 'rm']) {
      applyJointDelta(`${leg}_coxa`, 0, 0, 0);
      applyJointDelta(`${leg}_trochanterfemur`, 0, 0, 0);
      applyJointDelta(`${leg}_tibia`, 0, 0, 0);
      applyJointDelta(`${leg}_tarsus1`, 0, 0, 0);
    }
    for (const [leg, sgn] of [['lh', 1], ['rh', -1]]) {
      applyJointDelta(`${leg}_coxa`, 0.18 * sgn, -0.35 * sgn, -0.82 - stroke * 0.24);
      applyJointDelta(`${leg}_trochanterfemur`, 0, 0.72 + stroke * 0.28, 0);
      applyJointDelta(`${leg}_tibia`, 0, -0.42 - stroke * 0.22, 0);
      applyJointDelta(`${leg}_tarsus1`, 0, -0.25, 0);
    }
    applyJointDelta('c_head', 0, 0, 0);
  } else if (live.behavior === 'walk' || live.behavior === 'retreat') {
    // Distinct per-pair real Drosophila tripod stride!
    // Front pair (reach forward & pull), Mid pair (lateral sweep), Hind pair (rear push)
    const rev = live.behavior === 'retreat' ? 0.75 : 1.0;
    const legs = [
      ['lf', 0.34, 0.22, tA, sA], ['rf', 0.34, 0.22, tB, sB],
      ['lm', 0.24, 0.18, tB, sB], ['rm', 0.24, 0.18, tA, sA],
      ['lh', 0.30, 0.20, tA, sA], ['rh', 0.30, 0.20, tB, sB],
    ];
    for (const [leg, swAmp, liftAmp, ph, sw] of legs) {
      applyJointDelta(`${leg}_coxa`, 0, ph * swAmp * rev, 0);
      applyJointDelta(`${leg}_trochanterfemur`, 0, -sw * liftAmp, 0);
      applyJointDelta(`${leg}_tibia`, 0, sw * liftAmp * 1.45, 0);
      applyJointDelta(`${leg}_tarsus1`, 0, sw * 0.18, 0);
    }
    applyJointDelta('c_head', 0, Math.sin(walkPhase) * 0.04, 0);
  } else {
    // Alert pause or feeding: steady planted legs + lifelike head cocking!
    for (const leg of ['lf', 'rf', 'lm', 'rm', 'lh', 'rh']) {
      applyJointDelta(`${leg}_coxa`, 0, 0, 0);
      applyJointDelta(`${leg}_trochanterfemur`, 0, 0, 0);
      applyJointDelta(`${leg}_tibia`, 0, 0, 0);
      applyJointDelta(`${leg}_tarsus1`, 0, 0, 0);
    }
    const cock = live.behavior === 'pause' ? Math.sin(nowS * 2.4) * 0.16 : 0.06;
    const tilt = live.behavior === 'pause' ? Math.sin(nowS * 1.7) * 0.12 : 0;
    applyJointDelta('c_head', tilt, live.behavior === 'feed' ? 0.14 : 0, cock);
  }

  // Wings: buzzing flight, occasional pause flick, or wing-groom spread!
  if (live.flying && live.alive) {
    const buzz = Math.sin(performance.now() * 0.18) * 0.62;
    applyJointDelta('l_wing', 0.85 + buzz, 0.45, 0.35);
    applyJointDelta('r_wing', -0.85 - buzz, -0.45, -0.35);
  } else if (live.behavior === 'groom_wings') {
    const flick = Math.sin(nowS * 19.0) * 0.14;
    applyJointDelta('l_wing', 0.32 + flick, 0.12, 0);
    applyJointDelta('r_wing', -0.32 - flick, -0.12, 0);
  } else if (live.behavior === 'pause' && Math.sin(nowS * 3.1) > 0.92) {
    applyJointDelta('l_wing', 0.18, 0.06, 0);
    applyJointDelta('r_wing', -0.18, -0.06, 0);
  } else {
    const wShim = live.alive ? Math.sin(walkPhase * 1.8) * 0.025 : 0;
    applyJointDelta('l_wing', wShim, 0, 0);
    applyJointDelta('r_wing', -wShim, 0, 0);
  }

  // Antenna sniffing & MN9_L proboscis extension
  const sniff = live.alive ? Math.sin(performance.now() * 0.008) * 0.11 : 0;
  applyJointDelta('l_funiculus', 0, sniff, 0);
  applyJointDelta('r_funiculus', 0, -sniff, 0);
  const pExt = live.alive ? live.proboscis * 0.68 : 0;
  applyJointDelta('c_rostrum', 0, pExt, 0);
  applyJointDelta('c_haustellum', 0, -pExt * 0.72, 0);

  // Decay neuron glow & 3D rewiring beams smoothly
  if (brainGlowArr) {
    let dirty = false;
    const decay = live.alive ? 0.88 : 0.82;
    for (let i = 0; i < brainCount; i++) {
      if (brainGlowArr[i] > 0.01) { brainGlowArr[i] *= decay; dirty = true; }
      else if (brainGlowArr[i] > 0) brainGlowArr[i] = 0;
    }
    if (dirty) brainGlowAttr.needsUpdate = true;
  }
  // Decay organic rewiring fibers with a traveling surge wave from Calyx -> Pedunculus -> MBON
  let bDirty = false;
  for (let i = 0; i < MAX_BEAMS; i++) {
    if (beamLife[i] > 0.01) {
      beamLife[i] *= 0.925;
      const a = beamLife[i];
      const headT = Math.min(1.15, Math.max(0.0, (1.0 - a) * 1.45));
      const br = beamBaseCol[i * 3], bg = beamBaseCol[i * 3 + 1], bb = beamBaseCol[i * 3 + 2];
      const base = i * BEAM_STRIDE;
      for (let seg = 0; seg < BEAM_SEGS; seg++) {
        const segT = (seg + 0.5) / BEAM_SEGS;
        const dH = (segT - headT) / 0.24;
        const comet = Math.exp(-dH * dH);
        const lum = Math.min(1.35, a * (0.35 + 0.95 * comet));
        const o = base + seg * 6;
        beamCol[o] = Math.min(1.0, br * lum);
        beamCol[o + 1] = Math.min(1.0, bg * lum);
        beamCol[o + 2] = Math.min(1.0, bb * lum);
        beamCol[o + 3] = Math.min(1.0, br * lum);
        beamCol[o + 4] = Math.min(1.0, bg * lum);
        beamCol[o + 5] = Math.min(1.0, bb * lum);
      }
      bDirty = true;
    } else if (beamLife[i] > 0) {
      beamLife[i] = 0;
      const base = i * BEAM_STRIDE;
      for (let j = 0; j < BEAM_STRIDE; j++) beamCol[base + j] = 0;
      bDirty = true;
    }
  }
  if (bDirty) {
    beamGeo.attributes.color.needsUpdate = true;
  }

  // Advance traveling action-potential pulses along curved cubic axonal highways
  if (pulseGeo && pulseState.length && live.alive && !live.paused) {
    const pArr = pulseGeo.attributes.position.array;
    const boost = live.dw > 0.04 ? 1.85 : 1.0;
    const pOut = [0, 0, 0];
    for (let i = 0; i < pulseState.length; i++) {
      const ps = pulseState[i];
      ps.t = (ps.t + ps.speed * boost * dt) % 1.0;
      const cv = tractCurves[ps.curveIdx];
      evalCubicBezier(cv.p0, cv.p1, cv.p2, cv.p3, ps.t, pOut);
      pArr[i * 3] = pOut[0]; pArr[i * 3 + 1] = pOut[1]; pArr[i * 3 + 2] = pOut[2];
    }
    pulseGeo.attributes.position.needsUpdate = true;
  }

  // Smooth Whole-Brain <-> Zoom Mushroom Body transition
  if (live.zoomMB) {
    brainGoalTarget.copy(mbCenter);
    brainGoalPos.set(mbCenter.x + 0.15, mbCenter.y + 0.25, mbCenter.z + 0.95);
    brainCtrl.target.lerp(brainGoalTarget, 0.08);
    brainCam.position.lerp(brainGoalPos, 0.08);
  } else {
    brainCtrl.target.lerp(brainGoalTarget.set(0, 0, 0), 0.06);
  }

  // Subtle wash ring pulse
  wallMat.emissive.set(live.wash ? '#fbbf24' : '#000000');
  wallMat.emissiveIntensity = live.wash ? (0.45 + 0.35 * Math.sin(performance.now() * 0.015)) : 0.0;

  if (composer && !isMobileView) composer.render(); else arenaRenderer.render(arenaScene, arenaCam);
  if (!isMobileView || activeMobTab === 'brain') {
    brainCtrl.update();
    brainRenderer.render(brainScene, brainCam);
  }
}
animate();

window.addEventListener('resize', () => {
  isMobileView = window.matchMedia('(max-width: 900px)').matches;
  const pr = Math.min(window.devicePixelRatio, isMobileView ? 1.5 : 2);
  arenaRenderer.setPixelRatio(pr);
  brainRenderer.setPixelRatio(pr);
  brainRenderer.toneMappingExposure = isMobileView ? 0.82 : 0.96;
  if (brainMainMat) {
    brainMainMat.uniforms.uBaseSize.value = isMobileView ? 2.7 : 4.8;
    brainMainMat.uniforms.uAlphaScale.value = isMobileView ? 0.52 : 0.88;
  }
  if (brainTractMat) brainTractMat.opacity = isMobileView ? 0.16 : 0.20;
  if (brainPulseMat) brainPulseMat.size = isMobileView ? 0.028 : 0.036;
  if (brainShellMat) brainShellMat.uniforms.uRimOpacity.value = isMobileView ? 0.22 : 0.30;
  arenaCam.aspect = window.innerWidth / window.innerHeight;
  arenaCam.updateProjectionMatrix();
  arenaRenderer.setSize(window.innerWidth, window.innerHeight);
  if (composer) composer.setSize(window.innerWidth, window.innerHeight);
  resizeBrainCanvas();
});
