// worldMain.js — Fly World Alpha (Playable Click-on-World Connectome Sandbox)
// Science-First Core (real dualBrainWorker.js MaleCNS + FlyWire v783 + Winding 2023 larva)
// + Intentional Gameplay Layer (click-to-place world tools, Mind-Link, Thought Feed, Milestones).

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { SynapseMicroscope } from './synapseMicroscope.js';

const $ = (id) => document.getElementById(id);

const ARENA_R = 6.8;
const DARK_BASINS_DEG = [0, 90, 180, 315]; // V4.11b measured discrete EPG basins
const TOOL_HINTS = {
  inspect: 'Tool: Mind-Link — Click any fly, rival, or larva to inspect its live brain',
  peach: 'Tool: Drop Peach — Click anywhere on the soil to place a juicy nectar slice',
  mold: 'Tool: Drop Mold — Click anywhere on the soil to drop a bitter mold patch',
  dust: 'Tool: Puff Dust — Click anywhere to spawn dust and trigger real aDN grooming',
  predator: 'Tool: Predator — Click anywhere to swoop a hawk shadow through that spot',
};

let activeTool = 'inspect';
let darkMode = false;
let darkBlend = 0.0;
let rainMode = false;
let rainPoints = null, rainVel = null;
let audioOn = false, audioCtx = null, rainGain = null, lastSongBeep = 0;
let synapseScope = null;
let patchSeq = 1;
let linked = 'male'; // 'male' | 'male2' | 'female' | 'larva'
let worker = null;
let brainsReady = false;
let mRates = {}, fRates = {};
let mMeta = null, fMeta = null;

// Scene & lighting
let renderer, scene, camera, controls, groundMesh;
let hemiLight, sunLight, fillLight, rimLight, daySkyBg, nightSkyCol = new THREE.Color(0x070b18);
let dayFogCol = new THREE.Color(0xe1d6b2), nightFogCol = new THREE.Color(0x070b18);
const raycaster = new THREE.Raycaster();
const ptrNdc = new THREE.Vector2();
const ptrDown = { x: 0, y: 0 };

// Dynamic world objects
const peaches = [];
const molds = [];
const dustPuffs = [];
const eggs = [];
const larvae = [];
let predState = { active: false, t: 0, start: new THREE.Vector3(), end: new THREE.Vector3(), shadow: null };

// Mind-Link 3D brain renderer
let bRenderer, bScene, bCamera;
let mCloud = null, fCloud = null, lCloud = null;
let mBeams = null, fBeams = null;
let larvaCountTxt = '934n core';
let compassCv, compassCtx;
const compassState = { bumpDeg: 0, R: 0.85, darkElapsed: 0 };

// Milestones & thoughts
const milestones = { sweet: false, song: false, rival: false, escape: false, brood: false, night: false };
const thoughts = [];
let lastThoughtText = '';
let memoryScore = 0.0;
let clashCd = 0;

// Flies (male + rival male2 + female)
const makeFlyMem = () => new Map();
const male = {
  id: 'male', label: '♂ Adult Male (MaleCNS)', x: -1.8, z: -1.0, yaw: 0.8, speed: 0,
  mode: 'wander', wanderAng: 0.8, wanderCd: 2.0, fleeTimer: 0, groomTimer: 0, recoilTimer: 0,
  lungeTimer: 0, songTimer: 0, hopTimer: 0, hopDur: 0.52, hopH: 0.65, hopStart: { x: 0, z: 0 }, hopEnd: { x: 0, z: 0 },
  walkPhase: 0, singSide: 1, mem: makeFlyMem(), root: null, joints: {}, restQuats: {},
};
const male2 = {
  id: 'male2', label: '♂ Rival Male (MaleCNS)', x: 2.4, z: -2.0, yaw: -2.4, speed: 0,
  mode: 'wander', wanderAng: -2.4, wanderCd: 2.1, fleeTimer: 0, groomTimer: 0, recoilTimer: 0,
  lungeTimer: 0, songTimer: 0, hopTimer: 0, hopDur: 0.52, hopH: 0.65, hopStart: { x: 0, z: 0 }, hopEnd: { x: 0, z: 0 },
  walkPhase: 0, singSide: -1, mem: makeFlyMem(), root: null, joints: {}, restQuats: {},
};
const female = {
  id: 'female', label: '♀ Adult Female (FlyWire v783)', x: 1.9, z: 1.0, yaw: -2.1, speed: 0,
  mode: 'wander', wanderAng: -2.1, wanderCd: 2.4, fleeTimer: 0, groomTimer: 0, recoilTimer: 0,
  lungeTimer: 0, mated: false, eggCd: 9.0, hopTimer: 0, hopDur: 0.52, hopH: 0.60, hopStart: { x: 0, z: 0 }, hopEnd: { x: 0, z: 0 },
  walkPhase: 0, mem: makeFlyMem(), root: null, joints: {}, restQuats: {},
};

const wrapAngle = (a) => { while (a > Math.PI) a -= Math.PI * 2; while (a < -Math.PI) a += Math.PI * 2; return a; };
const lerpAngle = (a, b, t) => a + wrapAngle(b - a) * Math.min(1, t);
const smoothstep = (t) => { const c = Math.max(0, Math.min(1, t)); return c * c * (3 - 2 * c); };

function toast(msg) { const el = $('w-toast'); if (el) el.textContent = msg; }
function pushThought(msg) {
  if (!msg || msg === lastThoughtText) return;
  lastThoughtText = msg;
  thoughts.unshift(msg);
  if (thoughts.length > 4) thoughts.pop();
  const el = $('md-thought-list');
  if (el) el.innerHTML = thoughts.map((t) => `<div>${t}</div>`).join('');
}

function unlockMilestone(key, msg) {
  if (milestones[key]) return;
  milestones[key] = true;
  const row = document.querySelector(`.w-ms-row[data-ms="${key}"]`);
  if (row) {
    row.classList.add('done');
    const chk = row.querySelector('.ms-chk');
    if (chk) chk.textContent = '✓';
  }
  const cnt = Object.values(milestones).filter(Boolean).length;
  const cntEl = $('w-ms-cnt');
  if (cntEl) cntEl.textContent = `${cnt}/6`;
  toast(`🏆 Milestone ${cnt}/6: ${msg}`);
}

function makeSoilTex() {
  const c = document.createElement('canvas'); c.width = c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#5f4d37'; ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 600; i++) {
    ctx.fillStyle = i % 3 === 0 ? 'rgba(72,102,48,0.18)' : 'rgba(116,92,64,0.14)';
    ctx.beginPath(); ctx.arc(Math.random() * 512, Math.random() * 512, 8 + Math.random() * 28, 0, Math.PI * 2); ctx.fill();
  }
  for (let i = 0; i < 3200; i++) {
    const v = 42 + (Math.random() * 130) | 0;
    ctx.fillStyle = `rgba(${v + 16},${v + 6},${Math.max(0, v - 14)},0.25)`;
    ctx.fillRect(Math.random() * 512, Math.random() * 512, 2, 2);
  }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(3, 3);
  return t;
}

function makeSkyTex() {
  const c = document.createElement('canvas'); c.width = 512; c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0.0, '#72acd0'); g.addColorStop(0.45, '#cfe3d4'); g.addColorStop(0.75, '#f6e3b6'); g.addColorStop(1.0, '#8d7f59');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 512, 256);
  return new THREE.CanvasTexture(c);
}

function makePeachTopTex() {
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(128, 128, 12, 128, 128, 124);
  g.addColorStop(0, '#8f291c'); g.addColorStop(0.32, '#f4973c'); g.addColorStop(0.82, '#f8be63'); g.addColorStop(1, '#c94c2c');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 256, 256);
  return new THREE.CanvasTexture(c);
}

function initScene() {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  $('world-wrap').appendChild(renderer.domElement);

  scene = new THREE.Scene();
  daySkyBg = makeSkyTex();
  scene.background = daySkyBg;
  scene.fog = new THREE.FogExp2(0xe1d6b2, 0.017);

  camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.1, 90);
  camera.position.set(0.6, 6.8, 11.2);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 0.3, 0);
  controls.minDistance = 2.6;
  controls.maxDistance = 20;
  controls.maxPolarAngle = Math.PI * 0.47;

  hemiLight = new THREE.HemisphereLight(0xfef7d6, 0x2f3b26, 1.15);
  scene.add(hemiLight);
  sunLight = new THREE.DirectionalLight(0xfff0c4, 2.5);
  sunLight.position.set(9, 14, 6);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.left = -10; sunLight.shadow.camera.right = 10;
  sunLight.shadow.camera.top = 10; sunLight.shadow.camera.bottom = -10;
  scene.add(sunLight);
  fillLight = new THREE.DirectionalLight(0xbde0ff, 0.62); fillLight.position.set(-7, 5, -6); scene.add(fillLight);
  rimLight = new THREE.DirectionalLight(0xffd79a, 0.60); rimLight.position.set(-4, 4, -9); scene.add(rimLight);

  groundMesh = new THREE.Mesh(
    new THREE.CircleGeometry(ARENA_R + 0.6, 72),
    new THREE.MeshStandardMaterial({ map: makeSoilTex(), roughness: 0.94 })
  );
  groundMesh.rotation.x = -Math.PI / 2;
  groundMesh.receiveShadow = true;
  scene.add(groundMesh);

  const rim = new THREE.Mesh(
    new THREE.TorusGeometry(ARENA_R + 0.55, 0.48, 18, 72),
    new THREE.MeshStandardMaterial({ color: 0x6b4e34, roughness: 0.85 })
  );
  rim.rotation.x = Math.PI / 2; rim.position.y = 0.06; rim.receiveShadow = true; rim.castShadow = true;
  scene.add(rim);

  const glass = new THREE.Mesh(
    new THREE.CylinderGeometry(ARENA_R + 0.52, ARENA_R + 0.52, 1.25, 64, 1, true),
    new THREE.MeshStandardMaterial({ color: 0xeef8f4, roughness: 0.08, transparent: true, opacity: 0.11, side: THREE.DoubleSide, depthWrite: false })
  );
  glass.position.y = 0.68; scene.add(glass);

  // Overhead predator shadow disc
  predState.shadow = new THREE.Mesh(
    new THREE.CircleGeometry(2.5, 32),
    new THREE.MeshBasicMaterial({ color: 0x060a08, transparent: true, opacity: 0, depthWrite: false })
  );
  predState.shadow.rotation.x = -Math.PI / 2;
  predState.shadow.position.y = 0.04;
  scene.add(predState.shadow);

  // Branching climbable bark twig perch + botanical rim leaves
  const twigMat = new THREE.MeshStandardMaterial({ color: 0x5c4128, roughness: 0.88 });
  const mainTwig = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3([
      new THREE.Vector3(-4.8, 0.08, -3.2),
      new THREE.Vector3(-2.6, 0.34, -3.6),
      new THREE.Vector3(-0.6, 0.16, -3.1),
    ]), 16, 0.11, 8, false),
    twigMat
  );
  mainTwig.castShadow = true; mainTwig.receiveShadow = true; scene.add(mainTwig);
  const subTwig = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3([
      new THREE.Vector3(-2.6, 0.34, -3.6),
      new THREE.Vector3(-2.1, 0.62, -4.3),
    ]), 10, 0.065, 8, false),
    twigMat
  );
  subTwig.castShadow = true; scene.add(subTwig);
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x568234, roughness: 0.64, side: THREE.DoubleSide });
  [-2.6, -2.15, -1.7, -1.25, -0.78].forEach((ang, i) => {
    const lf = new THREE.Mesh(new THREE.PlaneGeometry(1.15, 2.5, 4, 8), leafMat);
    const r = ARENA_R + 0.68;
    lf.position.set(Math.cos(ang) * r, 0.85, Math.sin(ang) * r);
    lf.lookAt(0, 0.4, 0);
    lf.rotateX(-0.32 - (i % 2) * 0.14);
    lf.castShadow = true; scene.add(lf);
  });

  // Falling rain particle system (hidden until Rain toggled!)
  const rN = 260, rPos = new Float32Array(rN * 3);
  rainVel = new Float32Array(rN);
  for (let i = 0; i < rN; i++) {
    const a = Math.random() * Math.PI * 2, rr = Math.sqrt(Math.random()) * ARENA_R;
    rPos[i * 3] = Math.cos(a) * rr; rPos[i * 3 + 1] = Math.random() * 7.5; rPos[i * 3 + 2] = Math.sin(a) * rr;
    rainVel[i] = 6.5 + Math.random() * 3.5;
  }
  const rGeo = new THREE.BufferGeometry();
  rGeo.setAttribute('position', new THREE.BufferAttribute(rPos, 3));
  rainPoints = new THREE.Points(rGeo, new THREE.PointsMaterial({ color: 0xbae6fd, size: 0.085, transparent: true, opacity: 0.72 }));
  rainPoints.visible = false;
  scene.add(rainPoints);

  // Seed one peach and one mold patch
  dropPeach(-2.3, 1.2);
  dropMold(3.0, -1.8);

  // Load real dimorphic PBR fly model (Male + Rival Male + Female)
  new GLTFLoader().load('./assets/neuromechfly_rigged.glb', (gltf) => {
    setupFly(male, gltf.scene.clone(true), 'male');
    setupFly(male2, gltf.scene.clone(true), 'male2');
    setupFly(female, gltf.scene.clone(true), 'female');
    toast('Fly World Beta v1.0 live — 2 competing males, 1 female, spatial MB memory & rain!');
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    resizeBrainCv();
    if (synapseScope) synapseScope.resize();
  });
}

function setupFly(fly, model, role) {
  const isFemale = role === 'female';
  const isRival = role === 'male2';
  const root = new THREE.Group();
  root.userData.flyId = fly.id;
  model.scale.setScalar(isFemale ? 0.65 : 0.54);
  model.position.set(0, 0.06, 0);
  const haloCol = isFemale ? 0xfb7185 : (isRival ? 0xf59e0b : 0x38bdf8);
  const halo = new THREE.Mesh(
    new THREE.RingGeometry(isFemale ? 0.86 : 0.72, isFemale ? 0.95 : 0.80, 32),
    new THREE.MeshBasicMaterial({ color: haloCol, transparent: true, opacity: 0.36, side: THREE.DoubleSide, depthWrite: false })
  );
  halo.rotation.x = -Math.PI / 2; halo.position.y = 0.025;
  root.add(halo);
  fly.halo = halo;

  model.traverse((o) => {
    if (o.name) { fly.joints[o.name] = o; fly.restQuats[o.name] = o.quaternion.clone(); }
    if (o.isMesh) {
      o.castShadow = true; o.receiveShadow = true;
      o.material = o.material.clone();
      const nm = o.name || '';
      if (nm.includes('_eye')) { o.material.color.setHex(isRival ? 0xd97706 : 0xb91c1c); o.material.roughness = 0.16; }
      else if (nm.includes('_wing')) { o.castShadow = false; o.material.color.setHex(0xeef8ff); o.material.transparent = true; o.material.opacity = 0.42; o.material.depthWrite = false; o.material.side = THREE.DoubleSide; }
      else if (!isFemale && /abdomen[456]/.test(nm)) { o.material.color.setHex(isRival ? 0x1e140c : 0x14100d); }
      else if (isFemale && /abdomen[246]/.test(nm)) { o.material.color.setHex(0x3a2415); }
      else if (isFemale && /abdomen[135]/.test(nm)) { o.material.color.setHex(0xd49c54); }
      else { o.material.color.setHex(isFemale ? 0xbd803b : (isRival ? 0x7c4b1e : 0xa86b2c)); }
    }
  });
  root.add(model);
  root.position.set(fly.x, 0, fly.z);
  fly.root = root;
  scene.add(root);
}

function dropPeach(x, z) {
  if (peaches.length >= 6) {
    const old = peaches.shift();
    scene.remove(old.mesh);
  }
  const g = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(0.95, 1.12, 0.22, 32),
    [
      new THREE.MeshStandardMaterial({ color: 0xd96136, roughness: 0.55 }),
      new THREE.MeshStandardMaterial({ map: makePeachTopTex(), roughness: 0.34 }),
      new THREE.MeshStandardMaterial({ color: 0xb54026, roughness: 0.7 }),
    ]
  );
  body.position.y = 0.10; body.receiveShadow = true; body.castShadow = true;
  g.add(body);
  const pit = new THREE.Mesh(new THREE.SphereGeometry(0.24, 12, 10), new THREE.MeshStandardMaterial({ color: 0x6c3520, roughness: 0.7 }));
  pit.scale.set(1.15, 0.45, 0.9); pit.position.set(0.06, 0.22, 0);
  g.add(pit);
  const aura = new THREE.Mesh(
    new THREE.RingGeometry(1.14, 1.32, 32),
    new THREE.MeshBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  aura.rotation.x = -Math.PI / 2; aura.position.y = 0.025;
  g.add(aura);
  g.position.set(x, 0, z);
  scene.add(g);
  peaches.push({ id: `p${patchSeq++}`, x, z, r: 1.25, mesh: g, aura, mem: 0 });
}

function dropMold(x, z) {
  if (molds.length >= 6) {
    const old = molds.shift();
    scene.remove(old.mesh);
  }
  const g = new THREE.Group();
  const m = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.75, 2),
    new THREE.MeshStandardMaterial({ color: 0x3b4f41, roughness: 0.96 })
  );
  m.scale.set(1.25, 0.22, 1.1); m.position.y = 0.05; m.castShadow = true; m.receiveShadow = true;
  g.add(m);
  const aura = new THREE.Mesh(
    new THREE.RingGeometry(0.95, 1.12, 32),
    new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  aura.rotation.x = -Math.PI / 2; aura.position.y = 0.025;
  g.add(aura);
  g.position.set(x, 0, z);
  scene.add(g);
  molds.push({ id: `m${patchSeq++}`, x, z, r: 1.05, mesh: g, aura, mem: 0 });
}

function spawnDust(x, z) {
  const g = new THREE.Group();
  for (let i = 0; i < 14; i++) {
    const sp = new THREE.Mesh(
      new THREE.SphereGeometry(0.14 + Math.random() * 0.12, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0xe7d8b1, transparent: true, opacity: 0.65 })
    );
    sp.userData.off = new THREE.Vector3((Math.random() - 0.5) * 1.4, 0.1 + Math.random() * 0.9, (Math.random() - 0.5) * 1.4);
    sp.position.copy(sp.userData.off);
    g.add(sp);
  }
  g.position.set(x, 0.1, z);
  scene.add(g);
  dustPuffs.push({ x, z, t: 0, mesh: g });
}

function startPredator(tx, tz) {
  predState.active = true;
  predState.t = 0;
  const a = Math.random() * Math.PI * 2;
  predState.start.set(tx + Math.cos(a) * 8.5, 0, tz + Math.sin(a) * 8.5);
  predState.end.set(tx - Math.cos(a) * 8.5, 0, tz - Math.sin(a) * 8.5);
  toast('🦅 Hawk shadow swooping — watch LPLC2 → GF escape jump!');
}

function spawnEggAndLarva(x, z) {
  if (eggs.length + larvae.length >= 10) return;
  const eg = new THREE.Mesh(
    new THREE.SphereGeometry(0.08, 10, 8),
    new THREE.MeshStandardMaterial({ color: 0xfffef0, roughness: 0.2 })
  );
  eg.scale.set(0.75, 0.75, 1.5); eg.position.set(x, 0.22, z);
  scene.add(eg);
  eggs.push({ x, z, age: 0, mesh: eg });
  toast('🥚 Fresh egg laid — hatches into a Winding 2023 larva in ~5 s!');
}

function hatchLarva(x, z) {
  const g = new THREE.Group();
  g.userData.flyId = 'larva';
  const mat = new THREE.MeshStandardMaterial({ color: 0xfef3c7, roughness: 0.42 });
  for (let i = 0; i < 6; i++) {
    const seg = new THREE.Mesh(new THREE.SphereGeometry(0.11 - Math.abs(i - 2.5) * 0.012, 8, 8), mat);
    seg.position.z = (i - 2.5) * 0.14;
    g.add(seg);
  }
  g.position.set(x, 0.16, z);
  scene.add(g);
  larvae.push({ x, z, yaw: Math.random() * Math.PI * 2, t: 0, mesh: g });
  unlockMilestone('brood', 'New Generation — Larva hatched (click it to Mind-Link Winding 2023!)');
}

// Mind-Link 3D Brain Canvas
function initBrainCanvas() {
  const cv = $('md-brain-cv');
  bRenderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
  bRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  bScene = new THREE.Scene();
  bCamera = new THREE.PerspectiveCamera(40, 2, 0.1, 20);
  bCamera.position.set(0, 0.25, 3.0);
  compassCv = $('md-compass-cv');
  if (compassCv) compassCtx = compassCv.getContext('2d');
  resizeBrainCv();
}

function resizeBrainCv() {
  if (!bRenderer) return;
  const cv = $('md-brain-cv');
  const w = cv.clientWidth || 280, h = cv.clientHeight || 148;
  bRenderer.setSize(w, h, false);
  bCamera.aspect = w / h; bCamera.updateProjectionMatrix();
}

const ROLE_COLORS = [
  [0.24, 0.34, 0.42], [0.22, 0.74, 0.97], [0.18, 0.83, 0.75], [0.98, 0.75, 0.14],
  [0.96, 0.62, 0.04], [0.98, 0.44, 0.52], [0.29, 0.87, 0.50], [0.65, 0.55, 0.98],
];

function makeCloud(pos3d, roleTag) {
  const n = pos3d.length / 3;
  const base = new Float32Array(n * 3), cur = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const c = ROLE_COLORS[(roleTag && roleTag[i]) || 0] || ROLE_COLORS[0];
    base[i * 3] = cur[i * 3] = c[0] * 0.34;
    base[i * 3 + 1] = cur[i * 3 + 1] = c[1] * 0.34;
    base[i * 3 + 2] = cur[i * 3 + 2] = c[2] * 0.34;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos3d, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(cur, 3));
  const pts = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.052, vertexColors: true, transparent: true, opacity: 0.86, depthWrite: false }));
  bScene.add(pts);
  return { pts, base, cur, pos3d };
}

function pulseCloud(cl, spikes, rgb) {
  if (!cl) return;
  for (let i = 0; i < cl.cur.length; i++) cl.cur[i] = cl.cur[i] * 0.78 + cl.base[i] * 0.22;
  if (spikes) {
    for (let k = 0; k < spikes.length; k++) {
      const p = spikes[k] * 3;
      if (p + 2 < cl.cur.length) { cl.cur[p] = rgb[0]; cl.cur[p + 1] = rgb[1]; cl.cur[p + 2] = rgb[2]; }
    }
  }
  cl.pts.geometry.attributes.color.needsUpdate = true;
}

function initWorkerAndLarva() {
  worker = new Worker(new URL('./dualBrainWorker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (ev) => {
    const m = ev.data || {};
    if (m.type === 'ready') {
      mMeta = m.male; fMeta = m.female;
      mCloud = makeCloud(m.male.pos3d, m.male.roleTag);
      fCloud = makeCloud(m.female.pos3d, m.female.roleTag);
      brainsReady = true;
      $('w-rt-pill').textContent = 'Brains: LIVE';
      pushThought('Connected to real MaleCNS v1.0 & FlyWire v783 EM connectomes.');
    } else if (m.type === 'tick') {
      mRates = m.male.rates; fRates = m.female.rates;
      $('w-rt-pill').textContent = `Brains: ${m.rt.toFixed(2)}× RT`;
      pulseCloud(mCloud, m.male.spikes, [0.44, 0.84, 0.99]);
      pulseCloud(fCloud, m.female.spikes, [0.98, 0.56, 0.70]);
      updateMindGauges();
    } else if (m.type === 'error') {
      $('w-rt-pill').textContent = 'Brain Error';
      toast(`Brain worker error: ${m.message}`);
    }
  };
  worker.postMessage({
    cmd: 'init',
    femaleUrl: new URL('./assets/female_v783_gym_v10.bin', window.location.href).href,
    maleUrl: new URL('./assets/male_mcns_gym_v10.bin', window.location.href).href,
  });

  // Async load real Winding 2023 larval brain coords (DUALB01 binary header!)
  fetch('./assets/larva_winding2023_v10.bin')
    .then((r) => (r.ok ? r.arrayBuffer() : null))
    .then((buf) => {
      if (!buf) return;
      const dv = new DataView(buf);
      const metaLen = dv.getUint32(8, true);
      const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 12, metaLen)));
      const pad = (4 - (metaLen % 4)) % 4;
      let off = 12 + metaLen + pad;
      off += meta.n_neurons * 4;       // sub_to_full int32
      off += (meta.n_neurons + 1) * 4; // pre_indptr uint32
      off += meta.n_edges * 2;         // st_post uint16
      off += meta.n_edges * 2;         // st_cnt int16
      const pos3d = new Float32Array(buf, off, meta.n_neurons * 3).slice();
      off += meta.n_neurons * 12;
      const role = new Uint8Array(buf, off, meta.n_neurons).slice();
      lCloud = makeCloud(pos3d, role);
      lCloud.pts.visible = (linked === 'larva');
      larvaCountTxt = `${meta.n_neurons.toLocaleString()}n Winding 2023`;
    })
    .catch(() => {});
}

function setGauge(barId, valId, v, maxV) {
  const b = $(barId), t = $(valId);
  if (b) b.style.width = `${Math.min(100, (Math.max(0, v) / maxV) * 100).toFixed(1)}%`;
  if (t) t.textContent = Math.round(v);
}

function ensureAudio() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (!rainGain) {
    const buf = audioCtx.createBuffer(1, audioCtx.sampleRate * 2, audioCtx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1) * 0.12;
    const src = audioCtx.createBufferSource();
    src.buffer = buf; src.loop = true;
    const filt = audioCtx.createBiquadFilter(); filt.type = 'bandpass'; filt.frequency.value = 1400; filt.Q.value = 0.7;
    rainGain = audioCtx.createGain(); rainGain.gain.value = 0;
    src.connect(filt).connect(rainGain).connect(audioCtx.destination);
    src.start();
  }
}

function playSongBeep(now) {
  if (!audioOn || now - lastSongBeep < 145) return;
  lastSongBeep = now;
  ensureAudio();
  const t = audioCtx.currentTime;
  const o = audioCtx.createOscillator(), g = audioCtx.createGain();
  o.type = 'sawtooth'; o.frequency.setValueAtTime(165 + Math.random() * 24, t);
  g.gain.setValueAtTime(0.022, t); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.045);
  o.connect(g).connect(audioCtx.destination); o.start(t); o.stop(t + 0.05);
}

function updateMindGauges() {
  if (linked === 'male' || linked === 'male2') {
    const fm = linked === 'male2' ? male2 : male;
    $('md-name').textContent = linked === 'male2' ? '♂ Rival Male (MaleCNS)' : '♂ Adult Male (MaleCNS)';
    $('md-sub').textContent = `State: ${fm.mode} • ${fm.mem.size} memories • Click fly`;
    $('md-brain-tag').textContent = mMeta ? `${mMeta.nNeurons.toLocaleString()}n EM` : 'MaleCNS';
    setGauge('mg-feed', 'mv-feed', mRates.MN9 || 0, 120);
    setGauge('mg-court', 'mv-court', Math.max(mRates.P1_strict || 0, mRates.dPR1 || 0), 120);
    setGauge('mg-esc', 'mv-esc', mRates.GF || 0, 200);
    setGauge('mg-mem', 'mv-mem', memoryScore * 100, 100);
  } else if (linked === 'female') {
    $('md-name').textContent = '♀ Adult Female (FlyWire v783)';
    $('md-sub').textContent = `State: ${female.mode} • ${female.mated ? 'Mated' : 'Virgin'}`;
    $('md-brain-tag').textContent = fMeta ? `${fMeta.nNeurons.toLocaleString()}n EM` : 'FlyWire v783';
    setGauge('mg-feed', 'mv-feed', Math.max(fRates.MN9 || 0, fRates.oviDN || 0), 120);
    setGauge('mg-court', 'mv-court', Math.max(fRates.pC1a || 0, fRates.vpoDN || 0), 120);
    setGauge('mg-esc', 'mv-esc', fRates.GF || 0, 200);
    setGauge('mg-mem', 'mv-mem', memoryScore * 100, 100);
  } else {
    $('md-name').textContent = '🐛 L1 Larva (Winding 2023)';
    $('md-sub').textContent = 'Peristaltic foraging • Real EM coords';
    $('md-brain-tag').textContent = larvaCountTxt;
    setGauge('mg-feed', 'mv-feed', peaches.length > 0 ? 68 : 14, 100);
    setGauge('mg-court', 'mv-court', 0, 100);
    setGauge('mg-esc', 'mv-esc', predState.active ? 82 : 4, 100);
    setGauge('mg-mem', 'mv-mem', memoryScore * 100, 100);
  }
}

function drawCompass(dt) {
  if (!compassCtx) return;
  const focus = linked === 'female' ? female : male;
  const headDeg = ((THREE.MathUtils.radToDeg(focus.yaw) % 360) + 360) % 360;
  if (!darkMode) {
    const d = ((headDeg - compassState.bumpDeg + 540) % 360) - 180;
    compassState.bumpDeg = (compassState.bumpDeg + d * Math.min(1, dt * 6.0) + 360) % 360;
    compassState.R += (0.85 - compassState.R) * Math.min(1, dt * 4);
  } else {
    compassState.darkElapsed += dt;
    let bestB = DARK_BASINS_DEG[0], bestD = 999;
    for (const b of DARK_BASINS_DEG) {
      const dd = Math.abs(((b - compassState.bumpDeg + 540) % 360) - 180);
      if (dd < bestD) { bestD = dd; bestB = b; }
    }
    const bd = ((bestB - compassState.bumpDeg + 540) % 360) - 180;
    compassState.bumpDeg = (compassState.bumpDeg + bd * Math.min(1, dt * 0.6) + 360) % 360;
    compassState.R += (0.78 - compassState.R) * Math.min(1, dt * 1.5);
  }
  const ctx = compassCtx, cx = 42, cy = 42, rO = 36, rI = 23;
  ctx.clearRect(0, 0, 84, 84);
  for (let i = 0; i < 8; i++) {
    const wd = i * 45;
    const a0 = (wd - 90 - 20) * Math.PI / 180, a1 = (wd - 90 + 20) * Math.PI / 180;
    const diff = Math.abs(((wd - compassState.bumpDeg + 540) % 360) - 180);
    const act = Math.exp(-(diff * diff) / (2 * 34 * 34));
    ctx.beginPath(); ctx.arc(cx, cy, rO, a0, a1); ctx.arc(cx, cy, rI, a1, a0, true); ctx.closePath();
    ctx.fillStyle = darkMode
      ? `rgba(${Math.round(70 + act * 120)},${Math.round(58 + act * 92)},${Math.round(135 + act * 115)},${0.28 + act * 0.68})`
      : `rgba(${Math.round(35 + act * 30)},${Math.round(120 + act * 120)},${Math.round(130 + act * 90)},${0.24 + act * 0.72})`;
    ctx.fill();
    if (DARK_BASINS_DEG.includes(wd)) {
      ctx.strokeStyle = darkMode ? 'rgba(216,180,254,0.7)' : 'rgba(253,230,138,0.4)'; ctx.lineWidth = 1.2; ctx.stroke();
    }
  }
  const na = (compassState.bumpDeg - 90) * Math.PI / 180;
  ctx.strokeStyle = '#fde68a'; ctx.lineWidth = 2.2;
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(na) * 34, cy + Math.sin(na) * 34); ctx.stroke();
  const lbl = $('md-cmp-lbl');
  if (lbl) lbl.textContent = `EPG: ${Math.round(compassState.bumpDeg)}° • R=${compassState.R.toFixed(2)} • ${darkMode ? 'Dark NMDA 4-Basin' : 'Sun Lock'}`;
}

function nearestPatch(list, x, z) {
  let best = null, bd = 999;
  for (const p of list) {
    const d = Math.hypot(p.x - x, p.z - z);
    if (d < bd) { bd = d; best = p; }
  }
  return best ? { p: best, d: bd } : null;
}

function setJoint(fly, name, rx, ry, rz) {
  const j = fly.joints[name], q0 = fly.restQuats[name];
  if (!j || !q0) return;
  j.quaternion.copy(q0).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz)));
}

function stepFlies(dt, t) {
  // Smooth lighting
  darkBlend += ((darkMode ? 1 : 0) - darkBlend) * Math.min(1, dt * 2.5);
  hemiLight.intensity = THREE.MathUtils.lerp(1.15, 0.28, darkBlend);
  sunLight.intensity = THREE.MathUtils.lerp(2.5, 0.14, darkBlend);
  rimLight.intensity = THREE.MathUtils.lerp(0.60, 1.15, darkBlend);
  rimLight.color.setHex(darkBlend > 0.5 ? 0x67e8f9 : 0xffd79a);
  scene.fog.color.copy(dayFogCol).lerp(nightFogCol, darkBlend);
  scene.background = darkBlend > 0.55 ? nightSkyCol : daySkyBg;

  // Predator shadow
  let loomHz = 0;
  if (predState.active) {
    predState.t += dt * 0.42;
    const p = Math.min(1, predState.t);
    const sx = THREE.MathUtils.lerp(predState.start.x, predState.end.x, p);
    const sz = THREE.MathUtils.lerp(predState.start.z, predState.end.z, p);
    predState.shadow.position.set(sx, 0.04, sz);
    predState.shadow.material.opacity = Math.sin(p * Math.PI) * 0.58;
    const dM = Math.hypot(male.x - sx, male.z - sz), dF = Math.hypot(female.x - sx, female.z - sz);
    if (Math.min(dM, dF) < 3.6) loomHz = 180;
    if (predState.t >= 1) { predState.active = false; predState.shadow.material.opacity = 0; }
  }

  // Dust puffs
  let dustNearM = false, dustNearF = false;
  for (let i = dustPuffs.length - 1; i >= 0; i--) {
    const dp = dustPuffs[i]; dp.t += dt;
    const a = Math.max(0, 1 - dp.t / 3.0) * 0.65;
    dp.mesh.children.forEach((c) => {
      c.position.copy(c.userData.off).multiplyScalar(1 + dp.t * 0.7);
      c.material.opacity = a;
    });
    if (Math.hypot(male.x - dp.x, male.z - dp.z) < 2.2) dustNearM = true;
    if (Math.hypot(female.x - dp.x, female.z - dp.z) < 2.2) dustNearF = true;
    if (dp.t >= 3.0) { scene.remove(dp.mesh); dustPuffs.splice(i, 1); }
  }

  // Eggs -> Larvae
  for (let i = eggs.length - 1; i >= 0; i--) {
    eggs[i].age += dt;
    if (eggs[i].age >= 5.0) {
      const e = eggs.splice(i, 1)[0];
      scene.remove(e.mesh);
      hatchLarva(e.x, e.z);
    }
  }
  for (const l of larvae) {
    l.t += dt;
    const np = nearestPatch(peaches, l.x, l.z);
    if (np && np.d > 0.35) l.yaw = lerpAngle(l.yaw, Math.atan2(np.p.x - l.x, np.p.z - l.z), dt * 1.6);
    else l.yaw += (Math.random() - 0.5) * dt;
    l.x += Math.sin(l.yaw) * 0.22 * dt; l.z += Math.cos(l.yaw) * 0.22 * dt;
    l.mesh.position.set(l.x, 0.14, l.z);
    l.mesh.rotation.y = l.yaw;
    l.mesh.children.forEach((seg, idx) => {
      const wave = 1.0 + 0.16 * Math.sin(l.t * 7.5 - idx * 0.85);
      seg.scale.set(wave, 2.0 - wave, wave);
    });
  }

  if (rainPoints) {
    rainPoints.visible = rainMode;
    if (rainMode) {
      const rp = rainPoints.geometry.attributes.position.array;
      for (let i = 0; i < rainVel.length; i++) {
        rp[i * 3 + 1] -= rainVel[i] * dt;
        if (rp[i * 3 + 1] < 0) rp[i * 3 + 1] = 7.0 + Math.random() * 1.2;
      }
      rainPoints.geometry.attributes.position.needsUpdate = true;
    }
  }
  if (rainGain && audioCtx) rainGain.gain.setTargetAtTime(audioOn && rainMode ? 0.16 : 0.0, audioCtx.currentTime, 0.18);

  // Per-patch learned spatial MB aura decay/display
  peaches.forEach((p) => { p.aura.material.opacity = Math.min(0.68, p.mem * 0.65); });
  molds.forEach((m) => { m.aura.material.opacity = Math.min(0.68, m.mem * 0.65); });

  const mP = nearestPatch(peaches, male.x, male.z), fP = nearestPatch(peaches, female.x, female.z);
  const m2P = nearestPatch(peaches, male2.x, male2.z);
  const mM = nearestPatch(molds, male.x, male.z), fM = nearestPatch(molds, female.x, female.z);
  const m2M = nearestPatch(molds, male2.x, male2.z);
  const mOnPeach = mP && mP.d < mP.p.r, fOnPeach = fP && fP.d < fP.p.r, m2OnPeach = m2P && m2P.d < m2P.p.r;
  const mOnMold = mM && mM.d < mM.p.r, fOnMold = fM && fM.d < fM.p.r, m2OnMold = m2M && m2M.d < m2M.p.r;
  const distMF = Math.hypot(female.x - male.x, female.z - male.z);
  const distMM = Math.hypot(male2.x - male.x, male2.z - male.z);

  // Stamp real per-fly spatial MB memories (+PAM emerald on peach, -PPL1 crimson on mold!)
  if (mOnPeach) { male.mem.set(mP.p.id, 1.0); mP.p.mem = Math.min(1, mP.p.mem + dt * 0.45); }
  if (m2OnPeach) { male2.mem.set(m2P.p.id, 1.0); m2P.p.mem = Math.min(1, m2P.p.mem + dt * 0.45); }
  if (fOnPeach) { female.mem.set(fP.p.id, 1.0); fP.p.mem = Math.min(1, fP.p.mem + dt * 0.45); }
  if (mOnMold) { male.mem.set(mM.p.id, -1.0); mM.p.mem = Math.min(1, mM.p.mem + dt * 0.55); }
  if (m2OnMold) { male2.mem.set(m2M.p.id, -1.0); m2M.p.mem = Math.min(1, m2M.p.mem + dt * 0.55); }
  if (fOnMold) { female.mem.set(fM.p.id, -1.0); fM.p.mem = Math.min(1, fM.p.mem + dt * 0.55); }

  if (mOnPeach || fOnPeach || m2OnPeach) {
    memoryScore = Math.min(1, memoryScore + dt * 0.08);
    unlockMilestone('sweet', 'Sweet Tooth — Spatial +PAM memory stamped on peach!');
  }
  if (mOnMold || fOnMold || m2OnMold) {
    memoryScore = Math.min(1, memoryScore + dt * 0.05);
    pushThought('🧪 Bitter mold memory stamped (-PPL1) — flies steer around it!');
  }

  // Male-Male Territorial Lunging Clash (Tk / aIPg) near peach or female!
  clashCd = Math.max(0, clashCd - dt);
  if (distMM < 2.15 && clashCd <= 0 && !predState.active && male.fleeTimer <= 0 && male2.fleeTimer <= 0) {
    clashCd = 9.0;
    male.lungeTimer = 1.05; male2.lungeTimer = 1.05;
    male.yaw = Math.atan2(male2.x - male.x, male2.z - male.z);
    male2.yaw = Math.atan2(male.x - male2.x, male.z - male2.z);
    male2.recoilTimer = 1.2;
    unlockMilestone('rival', 'Rival Clash — Male–male territorial lunging (Tk/aIPg)!');
    pushThought('⚔️ Rival male encroached! Wing-threat & lunge!');
    toast('⚔️ Rival clash! ♂ Male lunged to defend territory (Tk/aIPg).');
  }

  // Feed live Synapse Microscope
  if (synapseScope) {
    synapseScope.step(
      dt,
      { pam: (mOnPeach || m2OnPeach) ? 0.95 : 0, ppl1: (mOnMold || m2OnMold || male.mode === 'flee') ? 0.95 : 0, kcPeach: (mOnPeach || m2OnPeach) ? 0.9 : 0.08, kcThreat: (mOnMold || male.mode === 'flee') ? 0.9 : 0.05 },
      { pam: fOnPeach ? 0.95 : 0, ppl1: (fOnMold || female.mode === 'flee') ? 0.95 : 0, kcPeach: fOnPeach ? 0.9 : 0.08, kcThreat: (fOnMold || female.mode === 'flee') ? 0.9 : 0.05 }
    );
  }

  // Push live sensory Hz to dual EM connectomes
  if (brainsReady && worker) {
    worker.postMessage({
      cmd: 'sensory',
      male: {
        lc10a: distMF < 9 ? (1 - distMF / 9) * 175 : 0,
        vab3: 0, p1: 0, cva: 0,
        dnSong: (distMF < 3.4 && !female.mated) ? 200 : 0,
        loom: loomHz,
        sugar: mOnPeach ? 160 : (mP && mP.d < 4 ? 50 : 0),
        bitter: mOnMold ? 160 : 0,
        dustEye: (dustNearM || rainMode) ? 145 : 0,
        dustAnt: (dustNearM || rainMode) ? 120 : 0,
      },
      female: {
        sag: female.mated ? 0 : 90, pc1a: 0, pc1de: 0,
        job: (male.mode === 'sing' && distMF < 4.0) ? 210 : 0,
        cva: 0, lc10a: distMF < 8 ? 80 : 0,
        loom: loomHz,
        sugar: fOnPeach ? 160 : (fP && fP.d < 4 ? 50 : 0),
        bitter: fOnMold ? 160 : 0,
        dustEye: (dustNearF || rainMode) ? 145 : 0,
      },
    });
  }

  // Closed-loop behavior from live EM rates
  if ((mRates.GF || 0) > 80) { male.fleeTimer = 1.6; male2.fleeTimer = 1.6; unlockMilestone('escape', 'Close Call — Predator shadow triggered real LPLC2 → GF escape!'); pushThought('🦅 LPLC2 → GF escape jump!'); }
  if ((fRates.GF || 0) > 75) { female.fleeTimer = 1.6; unlockMilestone('escape', 'Close Call — Predator shadow triggered real LPLC2 → GF escape!'); }
  if ((mRates.aDN || 0) > 25 && male.groomTimer <= 0) { male.groomTimer = 2.0; pushThought(rainMode ? '🌧️ Wet wings → aDN hydrophobic grooming!' : '💨 Dust on bristles → BM_InOm → aDN grooming!'); }
  if ((fRates.aDN || 0) > 10 && female.groomTimer <= 0) female.groomTimer = 2.0;
  if (mOnMold && male.recoilTimer <= 0) male.recoilTimer = 1.4;
  if (m2OnMold && male2.recoilTimer <= 0) male2.recoilTimer = 1.4;
  if (fOnMold && female.recoilTimer <= 0) female.recoilTimer = 1.4;

  [male, male2, female].forEach((fly) => {
    const isFem = fly.id === 'female';
    const nearPeach = fly.id === 'male2' ? m2P : (isFem ? fP : mP);
    const nearMold = fly.id === 'male2' ? m2M : (isFem ? fM : mM);
    const onPeach = fly.id === 'male2' ? m2OnPeach : (isFem ? fOnPeach : mOnPeach);
    fly.fleeTimer = Math.max(0, fly.fleeTimer - dt);
    fly.groomTimer = Math.max(0, fly.groomTimer - dt);
    fly.recoilTimer = Math.max(0, fly.recoilTimer - dt);
    fly.lungeTimer = Math.max(0, fly.lungeTimer - dt);

    if (fly.fleeTimer > 0) {
      fly.mode = 'flee'; fly.speed = 3.2;
      fly.yaw = lerpAngle(fly.yaw, Math.atan2(fly.x - predState.shadow.position.x, fly.z - predState.shadow.position.z), dt * 7);
    } else if (fly.lungeTimer > 0) {
      fly.mode = 'lunge'; fly.speed = fly.lungeTimer > 0.65 ? 1.35 : 0.0;
    } else if (fly.recoilTimer > 0) {
      fly.mode = 'recoil'; fly.speed = -0.95;
    } else if (fly.groomTimer > 0) {
      fly.mode = 'groom'; fly.speed = 0;
    } else if (fly.id === 'male' && distMF < 3.4 && ((mRates.dPR1 || 0) > 60 || (mRates.vPR6 || 0) > 5)) {
      fly.mode = 'sing'; fly.speed = 0;
      fly.yaw = lerpAngle(fly.yaw, Math.atan2(female.x - male.x, female.z - male.z), dt * 6);
      playSongBeep(t * 1000);
      unlockMilestone('song', 'Wing Song — Male singing 90° unilateral courtship song (dPR1/vPR6)!');
      pushThought('🎵 LC10a → P1 → dPR1 unilateral wing song!');
    } else if (onPeach) {
      fly.mode = 'feed'; fly.speed = 0;
      if (fly.id === linked) pushThought('🍑 Sipping peach nectar — MN9 active & +PAM memory!');
    } else {
      fly.mode = 'wander'; fly.speed = 0.92;
      fly.wanderCd -= dt;
      if (fly.wanderCd <= 0) {
        fly.wanderCd = 1.8 + Math.random() * 2.2;
        // Spatial MB Memory steering: actively avoid remembered bitter mold & return to remembered peach!
        if (nearMold && fly.mem.get(nearMold.p.id) < 0 && nearMold.d < 2.9) {
          fly.wanderAng = Math.atan2(fly.x - nearMold.p.x, fly.z - nearMold.p.z);
        } else if (nearPeach && (fly.mem.get(nearPeach.p.id) > 0 || Math.random() < 0.68)) {
          fly.wanderAng = Math.atan2(nearPeach.p.x - fly.x, nearPeach.p.z - fly.z) + (Math.random() - 0.5) * 0.45;
        } else {
          fly.wanderAng += (Math.random() - 0.5) * 1.5;
        }
      }
      fly.yaw = lerpAngle(fly.yaw, fly.wanderAng, dt * 2.4);
      if (!darkMode && fly.hopTimer <= 0 && Math.random() < dt * 0.05) {
        const a = fly.yaw + (Math.random() - 0.5) * 0.4, d = 1.4 + Math.random() * 1.2;
        fly.hopStart = { x: fly.x, z: fly.z };
        fly.hopEnd = { x: THREE.MathUtils.clamp(fly.x + Math.sin(a) * d, -4.8, 4.8), z: THREE.MathUtils.clamp(fly.z + Math.cos(a) * d, -4.8, 4.8) };
        fly.hopTimer = fly.hopDur;
      }
    }

    if (fly.hopTimer > 0 && fly.mode === 'wander') {
      fly.hopTimer = Math.max(0, fly.hopTimer - dt);
      const u = 1 - fly.hopTimer / fly.hopDur;
      fly.x = THREE.MathUtils.lerp(fly.hopStart.x, fly.hopEnd.x, smoothstep(u));
      fly.z = THREE.MathUtils.lerp(fly.hopStart.z, fly.hopEnd.z, smoothstep(u));
      fly.mode = 'hop'; fly.speed = 0;
    } else {
      fly.x += Math.sin(fly.yaw) * fly.speed * dt;
      fly.z += Math.cos(fly.yaw) * fly.speed * dt;
    }

    const r = Math.hypot(fly.x, fly.z);
    if (r > ARENA_R - 0.5) {
      fly.x = (fly.x / r) * (ARENA_R - 0.5);
      fly.z = (fly.z / r) * (ARENA_R - 0.5);
      fly.wanderAng = Math.atan2(-fly.x, -fly.z);
    }

    // Pose
    if (fly.root) {
      const groundY = onPeach ? 0.19 : 0;
      const hopY = fly.mode === 'hop' ? 4 * fly.hopH * (1 - fly.hopTimer / fly.hopDur) * (fly.hopTimer / fly.hopDur) : 0;
      const fleeY = fly.mode === 'flee' ? 0.25 + Math.abs(Math.sin(t * 15)) * 0.35 : 0;
      fly.root.position.set(fly.x, groundY + hopY + fleeY, fly.z);
      fly.root.rotation.set(0, fly.yaw - Math.PI * 0.5, fly.mode === 'hop' ? 0.18 : 0);
      if (fly.halo) fly.halo.material.opacity = (linked === fly.id ? 0.72 : 0.22);

      if (fly.mode === 'sing') { setJoint(fly, 'l_wing', 0, 1.15 + 0.14 * Math.sin(t * 58), 0.18); setJoint(fly, 'r_wing', 0, -0.04, 0); }
      else if (fly.mode === 'lunge') { const th = Math.abs(Math.sin(t * 32)) * 0.5; setJoint(fly, 'l_wing', 0, 0.72 + th, 0.34); setJoint(fly, 'r_wing', 0, -0.72 - th, -0.34); }
      else if (fly.mode === 'flee' || fly.mode === 'hop') { const f = Math.sin(t * 56) * 0.5; setJoint(fly, 'l_wing', 0, 0.35, 0.4 + f); setJoint(fly, 'r_wing', 0, -0.35, -0.4 - f); }
      else { setJoint(fly, 'l_wing', 0, 0.04, 0); setJoint(fly, 'r_wing', 0, -0.04, 0); }

      fly.walkPhase += fly.speed * dt * 15;
      const amp = Math.abs(fly.speed) > 0.01 ? Math.min(1, Math.abs(fly.speed) / 0.5) : 0;
      ['lf', 'lm', 'lh', 'rf', 'rm', 'rh'].forEach((lg, idx) => {
        if (fly.mode === 'groom' && (lg === 'lf' || lg === 'rf')) setJoint(fly, `${lg}_coxa`, -0.3, lg === 'lf' ? 0.3 : -0.3, -0.7 + 0.22 * Math.sin(t * 16 + idx));
        else setJoint(fly, `${lg}_coxa`, 0, Math.sin(fly.walkPhase + (idx % 2) * Math.PI) * amp * 0.25, 0);
      });
    }
  });
}

function handleWorldClick(e) {
  if (Math.hypot(e.clientX - ptrDown.x, e.clientY - ptrDown.y) > 6) return;
  const rect = renderer.domElement.getBoundingClientRect();
  ptrNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  ptrNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(ptrNdc, camera);

  if (activeTool === 'inspect') {
    const targets = [male.root, male2.root, female.root, ...larvae.map((l) => l.mesh)].filter(Boolean);
    const hits = raycaster.intersectObjects(targets, true);
    if (hits.length > 0) {
      let obj = hits[0].object;
      while (obj) {
        if (obj.userData && obj.userData.flyId) {
          linked = obj.userData.flyId;
          updateMindGauges();
          const nm = linked === 'male' ? 'Adult ♂ (MaleCNS)' : linked === 'male2' ? 'Rival ♂ (MaleCNS)' : linked === 'female' ? 'Adult ♀ (FlyWire v783)' : 'L1 Larva (Winding 2023)';
          toast(`🧠 Mind-Linked to ${nm}!`);
          return;
        }
        obj = obj.parent;
      }
    }
    return;
  }

  const gHit = raycaster.intersectObject(groundMesh);
  if (!gHit.length) return;
  const pt = gHit[0].point;
  const r = Math.hypot(pt.x, pt.z);
  const x = r > ARENA_R - 1.1 ? (pt.x / r) * (ARENA_R - 1.1) : pt.x;
  const z = r > ARENA_R - 1.1 ? (pt.z / r) * (ARENA_R - 1.1) : pt.z;

  if (activeTool === 'peach') { dropPeach(x, z); toast('🍑 Dropped fresh peach slice — watch flies smell & forage!'); }
  else if (activeTool === 'mold') { dropMold(x, z); toast('🧪 Dropped bitter mold patch — watch recoil & PPL1 flash!'); }
  else if (activeTool === 'dust') { spawnDust(x, z); toast('💨 Puffed sunlit dust — nearby flies groom via real aDN spikes!'); }
  else if (activeTool === 'predator') { startPredator(x, z); }
}

function wireUI() {
  renderer.domElement.addEventListener('pointerdown', (e) => { ptrDown.x = e.clientX; ptrDown.y = e.clientY; });
  renderer.domElement.addEventListener('pointerup', handleWorldClick);

  document.querySelectorAll('.wt-btn[data-tool]').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.wt-btn[data-tool]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      activeTool = b.dataset.tool;
      $('w-tool-hint').textContent = TOOL_HINTS[activeTool] || '';
    });
  });

  $('wt-dark').addEventListener('click', (e) => {
    darkMode = !darkMode;
    compassState.darkElapsed = 0;
    e.currentTarget.textContent = darkMode ? '☀️ Day' : '🌑 Dark';
    e.currentTarget.classList.toggle('is-dark', darkMode);
    if (darkMode) {
      unlockMilestone('night', 'Night Owl — Observing V4.11b EPG 4-basin compass in pitch darkness!');
      pushThought('🌑 Lights out! EPG compass holds via 150 ms slow NMDA.');
    } else {
      pushThought('☀️ Daylight! Visual ER landmark snaps EPG back to Sun Lock.');
    }
  });

  $('wt-rain').addEventListener('click', (e) => {
    rainMode = !rainMode;
    e.currentTarget.classList.toggle('is-rain', rainMode);
    if (rainMode) {
      toast('🌧️ Rain shower! Falling droplets trigger real hydrophobic aDN grooming.');
      pushThought('🌧️ Rain on wings → aDN grooming active!');
    } else {
      toast('🌤️ Rain cleared.');
    }
  });
  $('wt-syn').addEventListener('click', () => {
    if (!synapseScope) return;
    synapseScope.toggle();
    $('wt-syn').classList.toggle('active', synapseScope.open);
  });
  $('syn-close').addEventListener('click', () => $('wt-syn').classList.remove('active'));
  $('wt-audio').addEventListener('click', (e) => {
    audioOn = !audioOn;
    if (audioOn) ensureAudio();
    e.currentTarget.textContent = audioOn ? '🔊' : '🔇';
  });
  $('wt-egg').addEventListener('click', () => {
    const p = peaches[0] || { x: 0, z: 0 };
    spawnEggAndLarva(p.x + (Math.random() - 0.5) * 0.6, p.z + (Math.random() - 0.5) * 0.6);
  });
  $('wt-reset-cam').addEventListener('click', () => {
    camera.position.set(0.6, 6.8, 11.2);
    controls.target.set(0, 0.3, 0);
  });
  $('w-ms-btn').addEventListener('click', () => $('w-ms-card').classList.toggle('hidden'));
  $('md-collapse').addEventListener('click', (e) => {
    const c = $('mind-dock').classList.toggle('collapsed');
    e.currentTarget.textContent = c ? '+' : '–';
  });
}

let lastT = performance.now(), animT = 0;
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.001, (now - lastT) * 1e-3));
  lastT = now; animT += dt;

  stepFlies(dt, animT);
  drawCompass(dt);
  controls.update();
  renderer.render(scene, camera);

  if (bRenderer && bScene && bCamera) {
    if (mCloud) { mCloud.pts.visible = (linked === 'male' || linked === 'male2'); mCloud.pts.rotation.set(0.22, animT * 0.45, 0); }
    if (fCloud) { fCloud.pts.visible = linked === 'female'; fCloud.pts.rotation.set(0.22, -animT * 0.45, 0); }
    if (lCloud) { lCloud.pts.visible = linked === 'larva'; lCloud.pts.rotation.set(0.25, animT * 0.5, 0); }
    bRenderer.render(bScene, bCamera);
  }
}

initScene();
initBrainCanvas();
synapseScope = new SynapseMicroscope({
  win: $('syn-win'),
  canvas: $('syn-canvas'),
  btnClose: $('syn-close'),
  btnMale: $('syn-sex-m'),
  btnFemale: $('syn-sex-f'),
  btnPam: $('syn-pam'),
  btnPpl1: $('syn-ppl1'),
  camBtns: Array.from($('syn-zoom-seg').querySelectorAll('button')),
  stDelta: $('syn-st'),
  ltDelta: $('syn-lt'),
  countTxt: $('syn-cnt'),
  waveTxt: $('syn-wave-txt'),
  zoomLbl: $('syn-zoom-lbl'),
});
wireUI();
initWorkerAndLarva();
requestAnimationFrame(animate);
