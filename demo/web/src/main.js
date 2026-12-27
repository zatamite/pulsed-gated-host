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
  dw: 0,
  mn9: 0, dnaL: 0, dnaR: 0, pam: 0, ppl1: 0, mbonP: 0, mbonL: 0,
  val: 0, gate: 0.04, drift: 0, kc: 0, sim_ms: 0, rt: 0,
  jitter: 0, gateMode: 'local', reflexMode: 0, reflexTimer: 0,
  paused: false, xray: false, zoomMB: false,
};
let prevMeals = 0;
let prevAlive = true;
let prevFlying = false;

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
arenaRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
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
brainRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
brainRenderer.setSize(brainWrap.clientWidth, brainWrap.clientHeight);
brainWrap.appendChild(brainRenderer.domElement);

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

// Curved 3D axonal fiber strands + traveling action-potential pulses
const tractCurves = []; // each: { p0, p1, p2, col }
let pulseGeo = null;
let pulseState = []; // each: { curveIdx, t, speed }

function evalQuadBezier(p0, p1, p2, t, out) {
  const mt = 1 - t;
  out[0] = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0];
  out[1] = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1];
  out[2] = mt * mt * p0[2] + 2 * mt * t * p1[2] + t * t * p2[2];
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
  // Real FlyWire anatomical pathways: [srcGroup, dstGroup, strandCount]
  const pathways = [
    [1, 2, 130],  // ALPN -> Kenyon Cells
    [2, 4, 110],  // KC -> PAM MBON (reward)
    [2, 5, 110],  // KC -> PPL1 MBON (punishment)
    [4, 8, 42],   // PAM MBON -> CX / PFL3 steering
    [5, 8, 42],   // PPL1 MBON -> CX / PFL3 steering
    [9, 10, 26],  // LHPV10b1 -> DNa02 innate express
    [12, 8, 14],  // JO/DNx grooming -> CX
    [13, 10, 12], // MDN Moonwalker -> motor hub
  ];
  // Deterministic LCG PRNG so the connectome web looks structured & repeatable
  let seed = 783138;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

  const SEGS = 10;
  const posArr = [];
  const colArr = [];
  const aOut = [0, 0, 0], bOut = [0, 0, 0];

  for (const [sg, dg, count] of pathways) {
    const sp = pools[sg], dp = pools[dg];
    if (!sp || !sp.length || !dp || !dp.length) continue;
    const c0 = GROUP_COLORS[sg] || [0.5, 0.7, 1.0];
    const c1 = GROUP_COLORS[dg] || [1.0, 0.8, 0.4];
    for (let k = 0; k < count; k++) {
      const i0 = sp[Math.floor(rnd() * sp.length)];
      const i1 = dp[Math.floor(rnd() * dp.length)];
      const p0 = [xyz[i0 * 3], xyz[i0 * 3 + 1], xyz[i0 * 3 + 2]];
      const p2 = [xyz[i1 * 3], xyz[i1 * 3 + 1], xyz[i1 * 3 + 2]];
      // Midpoint bows gently outward from brain center for graceful organic fascicles
      const mx = (p0[0] + p2[0]) * 0.5;
      const my = (p0[1] + p2[1]) * 0.5;
      const mz = (p0[2] + p2[2]) * 0.5;
      const norm = Math.max(0.05, Math.hypot(mx, my, mz));
      const arch = 0.08 + rnd() * 0.14;
      const p1 = [
        mx + (mx / norm) * arch + (rnd() - 0.5) * 0.06,
        my + (my / norm) * arch + (rnd() - 0.5) * 0.06,
        mz + (mz / norm) * arch + (rnd() - 0.5) * 0.06,
      ];
      tractCurves.push({ p0, p1, p2, col: [(c0[0] + c1[0]) * 0.5, (c0[1] + c1[1]) * 0.5, (c0[2] + c1[2]) * 0.5] });
      for (let s = 0; s < SEGS; s++) {
        const t0 = s / SEGS, t1 = (s + 1) / SEGS;
        evalQuadBezier(p0, p1, p2, t0, aOut);
        evalQuadBezier(p0, p1, p2, t1, bOut);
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
    vertexColors: true, transparent: true, opacity: 0.22,
    blending: THREE.AdditiveBlending, depthWrite: false,
  });
  const tractLines = new THREE.LineSegments(tractGeo, tractMat);
  brainScene.add(tractLines);

  // 90 traveling action-potential pulses sliding along the axonal fibers
  const N_PULSE = Math.min(90, tractCurves.length);
  const pPos = new Float32Array(N_PULSE * 3);
  const pCol = new Float32Array(N_PULSE * 3);
  pulseState = [];
  for (let i = 0; i < N_PULSE; i++) {
    const cIdx = Math.floor(rnd() * tractCurves.length);
    const cv = tractCurves[cIdx];
    const t = rnd();
    evalQuadBezier(cv.p0, cv.p1, cv.p2, t, aOut);
    pPos[i * 3] = aOut[0]; pPos[i * 3 + 1] = aOut[1]; pPos[i * 3 + 2] = aOut[2];
    pCol[i * 3] = Math.min(1, cv.col[0] + 0.35);
    pCol[i * 3 + 1] = Math.min(1, cv.col[1] + 0.35);
    pCol[i * 3 + 2] = Math.min(1, cv.col[2] + 0.35);
    pulseState.push({ curveIdx: cIdx, t, speed: 0.32 + rnd() * 0.62 });
  }
  pulseGeo = new THREE.BufferGeometry();
  pulseGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pulseGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
  const pulseMat = new THREE.PointsMaterial({
    map: mistBokehTex, size: 0.055, vertexColors: true, transparent: true, opacity: 0.92,
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true,
  });
  const pulsePts = new THREE.Points(pulseGeo, pulseMat);
  brainScene.add(pulsePts);

  return { tractGeo, tractMat, pulseMat };
}

// Dynamic synaptic rewiring beams buffer (KC -> MBON gold/coral additive lines!)
const MAX_BEAMS = 140;
const beamPos = new Float32Array(MAX_BEAMS * 2 * 3);
const beamCol = new Float32Array(MAX_BEAMS * 2 * 3);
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

function spawnRewireBeam(preId, postId, cls) {
  if (!brainXYZ || preId < 0 || postId < 0 || preId >= brainCount || postId >= brainCount) return;
  const k = beamWrite;
  beamWrite = (beamWrite + 1) % MAX_BEAMS;
  beamPos[k * 6] = brainXYZ[preId * 3];
  beamPos[k * 6 + 1] = brainXYZ[preId * 3 + 1];
  beamPos[k * 6 + 2] = brainXYZ[preId * 3 + 2];
  beamPos[k * 6 + 3] = brainXYZ[postId * 3];
  beamPos[k * 6 + 4] = brainXYZ[postId * 3 + 1];
  beamPos[k * 6 + 5] = brainXYZ[postId * 3 + 2];
  // Gold for PAM reward rewiring, electric coral for PPL1 punishment rewiring
  const r = cls === 1 ? 1.0 : 1.0;
  const g = cls === 1 ? 0.80 : 0.30;
  const b = cls === 1 ? 0.16 : 0.48;
  beamBaseCol[k * 3] = r; beamBaseCol[k * 3 + 1] = g; beamBaseCol[k * 3 + 2] = b;
  beamLife[k] = 1.0;
  if (brainGlowArr) {
    brainGlowArr[preId] = 1.0;
    brainGlowArr[postId] = 1.0;
  }
}

function createBrainShaderMaterial(baseSize) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uBaseSize: { value: baseSize } },
    vertexShader: `
      attribute vec3 aColor;
      attribute float aBaseAlpha;
      attribute float aGlow;
      varying vec3 vColor;
      varying float vAlpha;
      uniform float uBaseSize;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        float glowBoost = 1.0 + aGlow * 4.2;
        gl_PointSize = clamp((uBaseSize * glowBoost) / max(0.32, -mvPos.z), 1.2, 24.0);
        vColor = mix(aColor, vec3(1.0, 0.98, 0.88), clamp(aGlow * 0.72, 0.0, 0.88));
        vAlpha = clamp(aBaseAlpha + aGlow * 0.95, 0.0, 1.0);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float core = exp(-d * d * 18.0);
        float halo = smoothstep(0.5, 0.0, d) * 0.45;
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
      alphas[i] = g === 0 ? 0.11 : (g >= 9 ? 0.98 : (g >= 3 ? 0.78 : 0.48));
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

    brainScene.add(new THREE.Points(geo, createBrainShaderMaterial(7.4)));
    const web = buildAxonalTractWeb(brainXYZ, brainGroupIds, N);

    // Synced miniature X-Ray brain + axonal fiber web + pulses + rewiring beams inside the fly's head!
    miniBrainGroup = new THREE.Points(geo, createBrainShaderMaterial(3.2));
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
    if (Math.hypot(hit.x - plume1.position.x, hit.z - plume1.position.z) < 10.5) { dragging = 1; controls.enabled = false; }
    else if (Math.hypot(hit.x - plume2.position.x, hit.z - plume2.position.z) < 10.5) { dragging = 2; controls.enabled = false; }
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

// ============================================================================
// 4. DUAL-MODE ENGINE CLIENT (Native C++17 WebSocket + Full v2.0 Web Parity)
// ============================================================================
let ws = null;
function sendCmd(obj) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }
function setStatus(txt) { const el = document.getElementById('status-text'); if (el) el.textContent = txt; }

function setModeBadge(mode) {
  live.mode = mode;
  const b = document.getElementById('mode-badge');
  const dl = document.getElementById('download-btn');
  if (mode === 'live') {
    b.className = 'badge badge-live'; b.textContent = '● LIVE 138,639-NEURON C++'; dl.style.display = 'none';
  } else {
    b.className = 'badge badge-web'; b.textContent = '● WEB DEMO MODE'; dl.style.display = 'inline-block';
  }
}

function tryConnectWS() {
  const isLocal = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
  if (!isLocal) { setModeBadge('web'); return; }
  try {
    ws = new WebSocket(`ws://${location.host}/ws`);
    const t = setTimeout(() => { if (live.mode !== 'live') setModeBadge('web'); }, 1500);
    ws.onopen = () => {
      clearTimeout(t); setModeBadge('live');
      setStatus('Live 138,639-neuron C++17 engine connected (consumable foraging + live plasticity beams!).');
    };
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type !== 'tick') return;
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
        dw: m.dw || 0,
        mn9: m.mn9, dnaL: m.dnaL, dnaR: m.dnaR,
        pam: m.pam, ppl1: m.ppl1, mbonP: m.mbonP, mbonL: m.mbonL,
        val: m.val, gate: m.gate, drift: m.drift,
        kc: m.kc, sim_ms: m.sim_ms, rt: m.rt,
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
    };
    ws.onclose = () => { if (live.mode === 'live') setModeBadge('web'); };
  } catch { setModeBadge('web'); }
}
tryConnectWS();

// Full v2.1 Web Demo Mode (bilateral antenna DNa02 chemotaxis + gated KC->MBON learning!)
let webAccum = 0, webFlightMs = 0, webFlightVx = 0, webFlightVy = 0, webRespawnMs = 0;
let webBoutMs = 1200, webGroomMs = 0, webRetreatMs = 0, webFlightCooldownMs = 0;
let webVal1 = 0.35, webVal2 = -0.15; // learned KC->MBON valence for LH_Odor1 & LH_Odor2
let webCastPhase = 0;
function spawnWebSugar() {
  for (let i = 0; i < 20; i++) {
    const a = Math.random() * Math.PI * 2, r = 18 + Math.random() * 32;
    const nx = Math.cos(a) * r, ny = Math.sin(a) * r;
    const p = live.swapped ? live.lh1 : live.lh2;
    if (Math.hypot(nx - live.x, ny - live.y) >= 24 && Math.hypot(nx - p[0], ny - p[1]) >= 26) {
      if (live.swapped) live.lh2 = [nx, ny]; else live.lh1 = [nx, ny];
      break;
    }
  }
  live.sugar_vol = 1.0;
  plume1.position.set(live.lh1[0], 0, live.lh1[1]);
  plume2.position.set(live.lh2[0], 0, live.lh2[1]);
}
function launchWebFlight(tx, ty) {
  if (!live.alive || live.flying) return;
  live.flying = true; webFlightMs = 0;
  const dx = tx - live.x, dy = ty - live.y, d = Math.max(1, Math.hypot(dx, dy));
  const travel = Math.max(20, Math.min(44, d));
  webFlightVx = (dx / d) * travel / 1.1; webFlightVy = (dy / d) * travel / 1.1;
  live.heading = Math.atan2(dy, dx);
  webFlightCooldownMs = 4200;
}

function stepWebFallback(dt) {
  if (live.paused) return;
  webAccum += dt;
  if (webAccum < 0.05) return;
  webAccum = 0;
  const s = 0.05;

  if (!live.alive) {
    live.mn9 = 0; live.dnaL = 0; live.dnaR = 0; live.kc = 0; live.dw = 0; live.speed = 0; live.z = 0;
    onTelemetryTick(); return;
  }
  live.surv_s += s;
  if (live.wash) { live.wash_ms -= 50; if (live.wash_ms <= 0) { live.wash = false; live.wash_ms = 0; } }
  if (live.reflexMode && live.reflexTimer > 0) { live.reflexTimer -= 50; if (live.reflexTimer <= 0) { live.reflexMode = 0; updateReflexButtons(); } }
  if (live.sugar_vol <= 0.001) { webRespawnMs -= 50; if (webRespawnMs <= 0) spawnWebSugar(); }
  webFlightCooldownMs = Math.max(0, webFlightCooldownMs - 50);

  // Exact bilateral antennae matching fly_brain_engine.cpp (2.5 mm forward, ±1.5 mm lateral)
  const antDx = Math.cos(live.heading) * 2.5, antDy = Math.sin(live.heading) * 2.5;
  const latX = -Math.sin(live.heading) * 1.5, latY = Math.cos(live.heading) * 1.5;
  const lx = live.x + antDx + latX, ly = live.y + antDy + latY;
  const rx = live.x + antDx - latX, ry = live.y + antDy - latY;
  const plume = (px, py, ox, oy) => {
    const dx = px - ox, dy = py - oy;
    return Math.exp(-(dx * dx + dy * dy) / (2 * 22.0 * 22.0));
  };
  const hasSug = live.sugar_vol > 0.001;
  const s1Scale = (!live.swapped && !hasSug) ? 0.05 : 1.0;
  const s2Scale = (live.swapped && !hasSug) ? 0.05 : 1.0;
  const c1L = plume(lx, ly, live.lh1[0], live.lh1[1]) * s1Scale;
  const c1R = plume(rx, ry, live.lh1[0], live.lh1[1]) * s1Scale;
  const c2L = plume(lx, ly, live.lh2[0], live.lh2[1]) * s2Scale;
  const c2R = plume(rx, ry, live.lh2[0], live.lh2[1]) * s2Scale;
  const c1Mean = 0.5 * (c1L + c1R);
  const c2Mean = 0.5 * (c2L + c2R);
  const odorPeak = Math.max(c1Mean, c2Mean);

  const sPlume = live.swapped ? live.lh2 : live.lh1;
  const bPlume = live.swapped ? live.lh1 : live.lh2;
  const mouthX = live.x + Math.cos(live.heading) * 3.0;
  const mouthY = live.y + Math.sin(live.heading) * 3.0;
  const ds = Math.hypot(mouthX - sPlume[0], mouthY - sPlume[1]);
  const db = Math.hypot(mouthX - bPlume[0], mouthY - bPlume[1]);
  const inSug = hasSug && !live.flying && ds < 5.0;
  const inBit = !live.flying && db < 5.8;

  const sugOn = live.reflexMode === 1 || live.reflexMode === 3 || inSug;
  const bitOn = live.reflexMode === 2 || live.reflexMode === 3 || inBit;
  const cliff = live.jitter >= 0.29;
  const sugRate = cliff ? 118 : 74;
  const bitSupp = cliff ? 0.634 : (live.jitter >= 0.19 ? 0.961 : 0.984);
  live.mn9 = sugOn ? (bitOn ? sugRate * (1 - bitSupp) : sugRate) : (Math.random() * 1.2);
  live.proboscis = Math.min(1, live.mn9 / 75);

  // Gated KC->MBON valence learning & wash retention (identical ordering to local C++ engine)
  const gT = live.gateMode === 'frozen' ? 0
    : live.gateMode === 'nogate' ? 0.95
    : live.gateMode === 'global' ? (live.wash ? 0.28 : 0.65)
    : (live.wash ? 0.04 : (sugOn || bitOn ? 0.78 : 0.06));
  live.gate = live.gate * 0.78 + gT * 0.22;
  const gateNow = live.gateMode === 'frozen' ? 0 : gT;
  if (inSug) {
    if (c1Mean >= c2Mean) webVal1 += (0.75 - webVal1) * gateNow * s * 0.9;
    else webVal2 += (0.75 - webVal2) * gateNow * s * 0.9;
  }
  if (inBit) {
    if (c1Mean >= c2Mean) webVal1 += (-0.75 - webVal1) * gateNow * s * 1.1;
    else webVal2 += (-0.75 - webVal2) * gateNow * s * 1.1;
  }
  if (live.wash) {
    const decay = gateNow * s * 0.45;
    webVal1 *= Math.max(0, 1 - decay);
    webVal2 *= Math.max(0, 1 - decay);
  }
  live.val = (c1Mean * webVal1 + c2Mean * webVal2) / Math.max(0.15, c1Mean + c2Mean);

  // Bilateral DNa02 L/R firing rates from antenna contrast + weak-odor casting (ZERO GPS!)
  webCastPhase += s * 1.9;
  const eff1 = 0.45 + webVal1; // innate LHPV10b1 + learned MBON valence
  const eff2 = 0.15 + webVal2;
  const castDrive = (1.0 - Math.min(1.0, odorPeak * 2.2)) * Math.sin(webCastPhase) * 18.0;
  const steerHz = (eff1 * (c1L - c1R) + eff2 * (c2L - c2R)) * 520.0 + castDrive + (Math.random() - 0.5) * 14.0;
  const baseDna = 26.0 + odorPeak * 22.0;
  live.dnaL = Math.max(0, baseDna + steerHz * 0.5);
  live.dnaR = Math.max(0, baseDna - steerHz * 0.5);

  if (inBit) {
    live.health = Math.max(0, live.health - (live.mn9 > 25 ? 0.16 : 0.015) * s);
    if (!live.flying && live.behavior !== 'retreat') {
      live.behavior = 'retreat'; webRetreatMs = 550;
    }
  } else if (live.energy > 0.25) live.health = Math.min(1, live.health + 0.008 * s);

  if (live.flying) {
    live.feeding = false; live.behavior = 'flight'; webFlightMs += 50;
    const u = Math.min(1, webFlightMs / 1100);
    live.z = 16 * Math.sin(Math.PI * u);
    live.x += webFlightVx * s; live.y += webFlightVy * s;
    live.speed = Math.hypot(webFlightVx, webFlightVy);
    live.energy = Math.max(0, live.energy - 0.03 * s);
    if (u >= 1) { live.flying = false; live.z = 0; live.behavior = 'pause'; webBoutMs = 600; }
  } else if (live.behavior === 'retreat') {
    live.feeding = false; webRetreatMs -= 50;
    live.speed = -9.5;
    live.x -= Math.cos(live.heading) * 9.5 * s; live.y -= Math.sin(live.heading) * 9.5 * s;
    if (webRetreatMs <= 0) {
      launchWebFlight(live.x + (live.x - bPlume[0]) * 2.5, live.y + (live.y - bPlume[1]) * 2.5);
      live.behavior = 'flight';
    }
  } else if (live.behavior === 'groom_head' || live.behavior === 'groom_wings') {
    live.feeding = false; live.speed = 0; webGroomMs -= 50;
    if (webGroomMs <= 0) { live.behavior = 'walk'; webBoutMs = 1100 + Math.random() * 800; }
  } else if (inSug) {
    live.feeding = true; live.behavior = 'feed'; live.speed = 0;
    live.sugar_vol = Math.max(0, live.sugar_vol - 0.56 * s);
    live.energy = Math.min(1, live.energy + 0.24 * s);
    if (live.sugar_vol <= 0.001) {
      live.meals += 1; live.energy = Math.min(1, live.energy + 0.22); live.feeding = false; webRespawnMs = 900;
      live.behavior = Math.random() < 0.55 ? 'groom_head' : 'groom_wings'; webGroomMs = 2300;
    }
  } else {
    live.feeding = false;
    if (live.energy < 0.45 && odorPeak < 0.22 && webFlightCooldownMs <= 0) {
      // Non-GPS hungry exploratory search hop along heading (biased inward near wall)
      const wallRad = Math.hypot(live.x, live.y);
      const baseAng = wallRad > 42 ? Math.atan2(-live.y, -live.x) : live.heading;
      const hopAng = baseAng + (Math.random() - 0.5) * 0.8;
      launchWebFlight(live.x + Math.cos(hopAng) * 26, live.y + Math.sin(hopAng) * 26);
      live.behavior = 'flight';
    } else {
      webBoutMs -= 50;
      if (webBoutMs <= 0) {
        if (live.behavior === 'walk') {
          const rp = Math.random();
          if (rp < 0.30) { live.behavior = 'groom_head'; webGroomMs = 2100; }
          else if (rp < 0.46) { live.behavior = 'groom_wings'; webGroomMs = 1900; }
          else { live.behavior = 'pause'; webBoutMs = 450 + Math.random() * 550; }
        } else { live.behavior = 'walk'; webBoutMs = 900 + Math.random() * 1100; }
      }
      if (live.behavior === 'pause') {
        live.speed = 0; live.energy = Math.max(0, live.energy - 0.006 * s);
      } else {
        live.behavior = 'walk';
        const tr = Math.max(-1.6, Math.min(1.6, ((live.dnaL - live.dnaR) / 40.0) * 1.4));
        live.heading += tr * s;
        live.speed = Math.max(9.5, Math.min(18.0, 11.5 + odorPeak * 5.0));
        live.x += Math.cos(live.heading) * live.speed * s;
        live.y += Math.sin(live.heading) * live.speed * s;
        live.energy = Math.max(0, live.energy - 0.015 * s);
      }
    }
  }
  const rad = Math.hypot(live.x, live.y);
  if (rad > 60) { live.x *= 59 / rad; live.y *= 59 / rad; live.heading = Math.atan2(-live.y, -live.x); }

  if (live.health <= 0.0001) { live.alive = false; live.cause = 'poison'; }
  else if (live.energy <= 0.0001) { live.alive = false; live.cause = 'starvation'; }

  const learningNow = live.gateMode !== 'frozen' && (sugOn || bitOn || (live.wash && live.gateMode !== 'local'));
  live.dw = learningNow ? (sugOn || bitOn ? 0.48 + Math.random() * 0.2 : 0.14) : 0.0;
  if (learningNow) live.drift = Math.min(0.45, live.drift + live.dw * 0.003);
  live.kc = live.wash ? 194 : Math.round(110 + Math.random() * 25);
  live.sim_ms += 50; live.rt = 1.0;

  if (brainGlowArr && kcPool.length) {
    for (let i = 0; i < 40; i++) brainGlowArr[kcPool[Math.floor(Math.random() * kcPool.length)]] = 0.85;
    if (live.behavior === 'groom_head' || live.behavior === 'groom_wings') {
      groomPool.forEach((id) => { brainGlowArr[id] = 1.0; });
    } else if (live.behavior === 'retreat') {
      mdnPool.forEach((id) => { brainGlowArr[id] = 1.0; });
    }
    if (learningNow && pamMbonPool.length && ppl1MbonPool.length) {
      const cls = bitOn ? 2 : 1;
      const pool = cls === 1 ? pamMbonPool : ppl1MbonPool;
      for (let i = 0; i < 8; i++) {
        spawnRewireBeam(kcPool[Math.floor(Math.random() * kcPool.length)], pool[Math.floor(Math.random() * pool.length)], cls);
      }
    }
    brainGlowAttr.needsUpdate = true;
  }
  onTelemetryTick();
}

function onTelemetryTick() {
  // Audio cues
  if (live.meals > prevMeals) { playTone(880, 0.18, 0.06, 'sine', 1320); }
  prevMeals = live.meals;
  if (live.flying && !prevFlying) playTone(180, 0.08, 0.03, 'triangle', 260);
  prevFlying = live.flying;
  if (buzzGain && audioCtx) buzzGain.gain.setTargetAtTime((soundOn && live.flying && live.alive) ? 0.025 : 0.0, audioCtx.currentTime, 0.04);
  if (!live.alive && prevAlive) {
    playTone(440, 0.9, 0.07, 'sine', 220);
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
  spawnWebSugar();
  const s = live.swapped ? live.lh2 : live.lh1;
  sendCmd({ cmd: 'drop_sugar', x: s[0], y: s[1] });
  setStatus('Fresh 100% Sugar droplet placed — watch the fly track, stop, and drink it!');
});

document.getElementById('btn-groom').addEventListener('click', () => {
  if (!live.alive || live.flying) return;
  live.behavior = live.behavior === 'groom_head' ? 'groom_wings' : 'groom_head';
  webGroomMs = 3200;
  sendCmd({ cmd: 'trigger_groom' });
  setStatus(live.behavior === 'groom_head'
    ? 'Grooming face & antennae! Stimulating real JO-C/E → DNx01/02 mechanosensory neurons.'
    : 'Grooming wings & abdomen with hind legs!');
});

document.getElementById('btn-flight').addEventListener('click', () => {
  const ang = Math.random() * Math.PI * 2, rad = 16 + Math.random() * 28;
  launchWebFlight(Math.cos(ang) * rad, Math.sin(ang) * rad);
  sendCmd({ cmd: 'buzz_flight' });
  setStatus('Short Drosophila buzz-flight hop triggered!');
});

document.getElementById('btn-swap').addEventListener('click', () => {
  live.swapped = !live.swapped; updatePlumeColors(); sendCmd({ cmd: 'swap_rules' });
  setStatus(live.swapped ? 'Rules SWAPPED! Emerald & Coral swapped roles — watch rewiring beams flare!' : 'Rules restored.');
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

document.getElementById('btn-zoom-mb').addEventListener('click', (e) => {
  live.zoomMB = !live.zoomMB; e.currentTarget.classList.toggle('active', live.zoomMB);
  e.currentTarget.textContent = live.zoomMB ? 'Whole Brain' : 'Zoom MB';
  document.getElementById('mb-labels').classList.toggle('hidden', !live.zoomMB);
  brainCtrl.autoRotate = !live.zoomMB;
});

document.getElementById('btn-pause').addEventListener('click', (e) => {
  live.paused = !live.paused; e.currentTarget.classList.toggle('active', live.paused);
  sendCmd({ cmd: 'toggle_pause' });
});

function doRevive() {
  document.getElementById('death-overlay').classList.add('hidden');
  Object.assign(live, { x: 0, y: 0, z: 0, heading: 0, drift: 0, sim_ms: 0, sugar_vol: 1, meals: 0, energy: 1, health: 1, alive: true, cause: '', surv_s: 0, flying: false, feeding: false, swapped: false, wash: false, reflexMode: 0 });
  prevAlive = true; prevMeals = 0; trailCount = 0; trailGeo.setDrawRange(0, 0);
  webVal1 = 0.35; webVal2 = -0.15; webFlightCooldownMs = 0; webCastPhase = 0;
  updatePlumeColors(); sendCmd({ cmd: 'revive' });
  setStatus('New fly spawned with fresh FlyWire v783 weights!');
}
document.getElementById('btn-reset').addEventListener('click', doRevive);
document.getElementById('btn-revive').addEventListener('click', doRevive);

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
  if (live.mode === 'web') stepWebFallback(dt);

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
  let bDirty = false;
  for (let i = 0; i < MAX_BEAMS; i++) {
    if (beamLife[i] > 0.01) {
      beamLife[i] *= 0.92;
      const a = beamLife[i];
      beamCol[i * 6] = beamBaseCol[i * 3] * a;
      beamCol[i * 6 + 1] = beamBaseCol[i * 3 + 1] * a;
      beamCol[i * 6 + 2] = beamBaseCol[i * 3 + 2] * a;
      beamCol[i * 6 + 3] = beamBaseCol[i * 3] * a;
      beamCol[i * 6 + 4] = beamBaseCol[i * 3 + 1] * a;
      beamCol[i * 6 + 5] = beamBaseCol[i * 3 + 2] * a;
      bDirty = true;
    } else if (beamLife[i] > 0) {
      beamLife[i] = 0;
      for (let j = 0; j < 6; j++) beamCol[i * 6 + j] = 0;
      bDirty = true;
    }
  }
  if (bDirty) {
    beamGeo.attributes.position.needsUpdate = true;
    beamGeo.attributes.color.needsUpdate = true;
  }

  // Advance traveling action-potential pulses along curved axonal fibers
  if (pulseGeo && pulseState.length && live.alive && !live.paused) {
    const pArr = pulseGeo.attributes.position.array;
    const boost = live.dw > 0.04 ? 1.85 : 1.0;
    const pOut = [0, 0, 0];
    for (let i = 0; i < pulseState.length; i++) {
      const ps = pulseState[i];
      ps.t = (ps.t + ps.speed * boost * dt) % 1.0;
      const cv = tractCurves[ps.curveIdx];
      evalQuadBezier(cv.p0, cv.p1, cv.p2, ps.t, pOut);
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

  brainCtrl.update();
  if (composer) composer.render(); else arenaRenderer.render(arenaScene, arenaCam);
  brainRenderer.render(brainScene, brainCam);
}
animate();

window.addEventListener('resize', () => {
  arenaCam.aspect = window.innerWidth / window.innerHeight;
  arenaCam.updateProjectionMatrix();
  arenaRenderer.setSize(window.innerWidth, window.innerHeight);
  if (composer) composer.setSize(window.innerWidth, window.innerHeight);
  const bw = brainWrap.clientWidth, bh = Math.max(1, brainWrap.clientHeight);
  brainCam.aspect = bw / bh;
  brainCam.updateProjectionMatrix();
  brainRenderer.setSize(bw, bh);
});
