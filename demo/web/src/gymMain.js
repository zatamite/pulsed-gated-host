// gymMain.js — Living Dual-Fly Gym v10.3
// Sunlit naturalistic 3D terrarium hosting Male (MaleCNS v1.0) + Female (FlyWire v783)
// running BOTH real EM sub-connectomes live in dualBrainWorker.js.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { SynapseMicroscope } from './synapseMicroscope.js';
import { GymAudio } from './gymAudio.js';

const $ = (id) => document.getElementById(id);

const ARENA_R = 6.2;          // world units (1 unit = 2.0 mm -> ~25 mm diameter micro-terrarium)
const UNIT_TO_MM = 2.0;
const PEACH_POS = new THREE.Vector2(-2.3, 1.3);
const PEACH_R = 1.65;
const BITTER_POS = new THREE.Vector2(2.7, -1.6);
const BITTER_R = 1.25;
const COP_PHASE_A_S = 5.0;    // ~6 min bio at 60x clock (Crickmore pre-transfer lock)
const COP_TOTAL_S = 16.0;     // ~20 min bio at 60x clock
const MATED_WINDOW_S = 360.0; // calm realistic refractory period (6 min before naturally receptive again)
const MALE_REFRACT_S = 120.0; // 2 min male satiety cooldown after mating

let worker = null;
let brainsReady = false;
let fRates = { pop_hz: 0 };
let mRates = { pop_hz: 0 };
let lastTickMs = 0;

// Three.js — Terrarium
let renderer, scene, camera, controls;
let camMode = 'wide';
let predatorGroup, predatorShadow, dustGroup;
let eggsGroup, eggMeshes = [];
let broodGroup, larvae = [], offspringFlies = [];
let firstbornChild = null;
let childCounter = 0;
let selectedChild = null;
let flyTemplateModel = null;
let cbRenderer = null, cbScene = null, cbCamera = null, cbControls = null;
let cbCloud = null, cbCorePos = null, cbAdultPos = null, cbCurPos = null, cbBaseCol = null, cbCurCol = null, cbBeams = null, cbSexBuilt = null;
let cbFlashTimer = 0;
let larvaRealPos = null; // Real Winding et al. (2023) larval 3D coordinates (loaded async from larva_winding2023_v10.bin)
let larvaRealRole = null;
let larvaMeta = null;
const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
let ptrDownXY = { x: 0, y: 0 };
let cvaMistMesh;
let peachAromaRing;
let peachMemAura, moldMemAura;
let mainPeachMem = 0, mainMoldMem = 0;
let groundMesh = null, peachTexShared = null, soilBumpShared = null;
const extraPeaches = [];
const extraMolds = [];
let dropSeq = 1;
let dropToolTimer = 0;
let rainLines = null, rainVel = null, rainRipples = [];
let sunbeamGroup = null, sunbeamMats = [];
const predShadowTextures = {};
const PRED_CYCLE = ['hand', 'dragonfly', 'spider'];
let predCycleIdx = 0;
let dustMotes;
let synapseScope = null;
let hemiLight = null, sunLight = null, fillLight = null, rimLight = null;
let daySkyBg = null, nightSkyCol = new THREE.Color(0x090d1a);
let dayFogCol = new THREE.Color(0xe4d7b2), nightFogCol = new THREE.Color(0x090d1a);
const DARK_BASINS_DEG = [0, 90, 180, 315]; // V4.11b measured discrete EPG basins
const compassState = { bumpDeg: 0, R: 0.85, darkElapsed: 0 };
let compassCv = null, compassCtx = null;

// Three.js — Dual 3D Brains overlay canvas
let bRenderer, bScene, bCamera, bControls;
let bViewMode = 'both';
let fCloud = null, mCloud = null;
let fBaseCol = null, mBaseCol = null;
let fCurCol = null, mCurCol = null;
let fBeams = null, mBeams = null;
let fMeta = null, mMeta = null;

const makePose = () => ({
  baseY: 0, pitchZ: 0, lwY: 0.04, lwZ: 0, rwY: -0.04, rwZ: 0, abd3: 0, abd5: 0, headZ: 0, clasp: 0,
});
function smoothstep(t) {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

// Flies
const male = {
  x: -2.1, z: -1.6, yaw: 0.6, speed: 0,
  mode: 'wander',       // wander | chase | tap | sing | approach_mount | vault | mount | dismount | groom | feed | recoil | flee
  arousal: 0.28,        // calm warm-up on load so they forage & explore first
  refractTimer: 22.0,   // ~22s peaceful life before first natural courtship (use Encounter anytime!)
  groomTimer: 0,
  fleeTimer: 0,
  recoilTimer: 0,
  feedTimer: 0,
  songTimer: 0,
  tapTimer: 0,
  approachTimer: 0,
  vaultT: 0,
  vaultStart: { x: 0, z: 0, yaw: 0 },
  dismountT: 0,
  mountBlend: 0,        // 0..1 smooth physical climb blend
  singSide: 1,          // +1 left wing, -1 right wing
  wanderAng: 0.4,
  wanderCd: 2.0,
  walkPhase: 0,
  hopTimer: 0, hopDur: 0.55, hopHeight: 0.65, hopStart: { x: 0, z: 0 }, hopEnd: { x: 0, z: 0 },
  mem: new Map(),
  pose: makePose(),
  root: null, model: null, joints: {}, restQuats: {},
};

const female = {
  x: 1.8, z: 1.1, yaw: -2.0, speed: 0,
  mode: 'wander',       // wander | feed | accept | reject | fend | mounted | groom | recoil | flee | lay_egg
  mated: false,
  matedTimer: 0,
  cvaCoat: 0.0,         // 0..1 volatile male cVA transferred during copulation
  receptivity: 0.0,     // integrates real JO-B song spikes (resets when mated)
  rejectCd: 0,
  fendTimer: 0,
  fendCd: 0,
  groomTimer: 0,
  fleeTimer: 0,
  recoilTimer: 0,
  feedTimer: 0,
  eggCd: 5.5,
  layActive: false,
  layT: 0,
  layPhase: 'none',     // none | probe | deposit | lift
  eggDeposited: false,
  wanderAng: -1.8,
  wanderCd: 2.5,
  walkPhase: 0,
  hopTimer: 0, hopDur: 0.55, hopHeight: 0.60, hopStart: { x: 0, z: 0 }, hopEnd: { x: 0, z: 0 },
  mem: new Map(),
  pose: makePose(),
  root: null, model: null, joints: {}, restQuats: {},
};

// Shared world events
const world = {
  autoLife: true,
  autoCd: 9.0,
  predActive: false,
  predT: 0,
  predKind: 'hand',
  predHeading: 0,
  predStart: new THREE.Vector2(-10, -4),
  predEnd: new THREE.Vector2(10, 4),
  dustActive: false,
  dustT: 0,
  sugarBoost: 0,
  bitterPulse: 0,
  copTimer: 0,
  copTransferDone: false,
  encounterCd: 0,
  dustSensTimer: 0,
  darkMode: false,
  darkBlend: 0.0,
  darkAutoTimer: 0.0,
  rainMode: false,
  dropTool: null, // null | 'peach' | 'mold'
  toastText: '',
};

// Leaky neuromuscular command integrators (anti-jitter Schmitt-trigger smoothing)
// Strictly driven by LIVE EM connectome spikes returned from dualBrainWorker.js!
const mCmd = { flee: 0, groom: 0, chase: 0, song: 0, fleeOn: false, groomOn: false, chaseOn: false, songOn: false };
const fCmd = { flee: 0, groom: 0, accept: 0, fleeOn: false, groomOn: false };

function integ(val, active, dt, tau = 0.28) {
  const k = Math.min(1, dt / tau);
  return val + ((active ? 1.0 : 0.0) - val) * k;
}
function schmitt(val, prevOn, onTh = 0.42, offTh = 0.16) {
  return prevOn ? (val > offTh) : (val > onTh);
}

// Procedural Web Audio engine (ambience, rain droplets, night crickets, authentic pulse+sine courtship song, reactive foley)
const gymAudio = new GymAudio();

function toast(msg) {
  world.toastText = msg;
  const el = $('event-toast');
  if (el) el.textContent = msg;
}

function wrapAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function lerpAngle(a, b, t) {
  return a + wrapAngle(b - a) * Math.min(1, t);
}

function setJointRot(fly, name, rx, ry, rz) {
  const j = fly.joints[name];
  const q0 = fly.restQuats[name];
  if (!j || !q0) return;
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
  j.quaternion.copy(q0).multiply(q);
}

// -----------------------------------------------------------------------------
// Procedural PBR Textures (Soil, Peach Flesh, Bark, Veined Leaf, Golden Sky)
// -----------------------------------------------------------------------------
function makeSoilTextures() {
  const c = document.createElement('canvas');
  const b = document.createElement('canvas');
  c.width = b.width = 512; c.height = b.height = 512;
  const ctx = c.getContext('2d');
  const btx = b.getContext('2d');
  ctx.fillStyle = '#5e4c36';
  ctx.fillRect(0, 0, 512, 512);
  btx.fillStyle = '#787878';
  btx.fillRect(0, 0, 512, 512);
  // Rich humus, clay, and subtle moss blotches
  for (let i = 0; i < 650; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const r = 6 + Math.random() * 34;
    const roll = Math.random();
    if (roll < 0.28) {
      ctx.fillStyle = `rgba(${68 + (Math.random() * 26) | 0}, ${98 + (Math.random() * 32) | 0}, ${48 + (Math.random() * 20) | 0}, ${0.12 + Math.random() * 0.16})`;
      btx.fillStyle = `rgba(170,170,170,0.16)`;
    } else if (roll < 0.62) {
      ctx.fillStyle = `rgba(${62 + (Math.random() * 30) | 0}, ${48 + (Math.random() * 24) | 0}, ${32 + (Math.random() * 18) | 0}, ${0.14 + Math.random() * 0.18})`;
      btx.fillStyle = `rgba(55,55,55,0.16)`;
    } else {
      ctx.fillStyle = `rgba(${122 + (Math.random() * 36) | 0}, ${98 + (Math.random() * 30) | 0}, ${72 + (Math.random() * 24) | 0}, ${0.10 + Math.random() * 0.14})`;
      btx.fillStyle = `rgba(195,195,195,0.14)`;
    }
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    btx.beginPath(); btx.arc(x, y, r, 0, Math.PI * 2); btx.fill();
  }
  // Fine grit, humus flecks, tiny quartz pebbles
  for (let i = 0; i < 4200; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const s = Math.random() < 0.15 ? 3 : 2;
    const v = 38 + (Math.random() * 145) | 0;
    ctx.fillStyle = `rgba(${v + 20}, ${v + 8}, ${Math.max(0, v - 14)}, ${0.18 + Math.random() * 0.28})`;
    ctx.fillRect(x, y, s, s);
    btx.fillStyle = `rgba(${v},${v},${v},0.45)`;
    btx.fillRect(x, y, s, s);
  }
  const map = new THREE.CanvasTexture(c);
  const bumpMap = new THREE.CanvasTexture(b);
  map.wrapS = map.wrapT = bumpMap.wrapS = bumpMap.wrapT = THREE.RepeatWrapping;
  map.repeat.set(3, 3);
  bumpMap.repeat.set(3, 3);
  return { map, bumpMap };
}

function makePeachTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const ctx = c.getContext('2d');
  const cx = 256, cy = 256;
  // Juicy radial gradient from crimson pit cavity -> warm amber-peach -> coral blush skin
  const g = ctx.createRadialGradient(cx, cy, 24, cx, cy, 250);
  g.addColorStop(0.00, '#8f291c');
  g.addColorStop(0.18, '#c94c2c');
  g.addColorStop(0.36, '#f4973c');
  g.addColorStop(0.76, '#f8be63');
  g.addColorStop(0.92, '#eb6b3f');
  g.addColorStop(1.00, '#b53f28');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 512, 512);
  // Radial juicy flesh fibers
  for (let i = 0; i < 160; i++) {
    const a = (i / 160) * Math.PI * 2 + (Math.random() - 0.5) * 0.02;
    ctx.strokeStyle = i % 2 === 0 ? 'rgba(255, 240, 196, 0.24)' : 'rgba(196, 72, 34, 0.16)';
    ctx.lineWidth = 1.5 + Math.random() * 2.5;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * 42, cy + Math.sin(a) * 42);
    ctx.lineTo(cx + Math.cos(a) * 238, cy + Math.sin(a) * 238);
    ctx.stroke();
  }
  return new THREE.CanvasTexture(c);
}

function makeLeafTexture() {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 512;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 256, 512);
  g.addColorStop(0, '#4f7d2e');
  g.addColorStop(0.5, '#649439');
  g.addColorStop(1, '#3e6223');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 512);
  // Midrib vein
  ctx.strokeStyle = 'rgba(166, 206, 108, 0.55)';
  ctx.lineWidth = 6;
  ctx.beginPath(); ctx.moveTo(128, 12); ctx.lineTo(128, 500); ctx.stroke();
  // Lateral feather veins
  ctx.lineWidth = 2.5;
  for (let y = 55; y < 465; y += 36) {
    ctx.strokeStyle = 'rgba(176, 214, 118, 0.36)';
    ctx.beginPath(); ctx.moveTo(128, y); ctx.quadraticCurveTo(75, y - 16, 14, y - 48); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(128, y); ctx.quadraticCurveTo(181, y - 16, 242, y - 48); ctx.stroke();
  }
  return new THREE.CanvasTexture(c);
}

function makeBarkTexture() {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 256;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#4e3927';
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 90; i++) {
    const x = Math.random() * 256;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(34,24,16,0.45)' : 'rgba(112,88,62,0.30)';
    ctx.fillRect(x, 0, 2 + Math.random() * 5, 256);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(3, 1);
  return t;
}

function makeBumpyRock(radius, seed, flattenY = 0.38) {
  const geo = new THREE.IcosahedronGeometry(radius, 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const n = 1.0 + 0.14 * Math.sin(x * 4.2 + seed) * Math.cos(z * 3.7 + seed * 1.3) + 0.08 * Math.sin(y * 5.1 - seed);
    pos.setXYZ(i, x * n * 1.18, y * n * flattenY, z * n * 0.94);
  }
  geo.computeVertexNormals();
  return geo;
}

function makeCurvedLeaf(width, length, leafMat) {
  const geo = new THREE.PlaneGeometry(width, length, 6, 12);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const u = pos.getX(i) / (width * 0.5);       // -1..1
    const v = Math.max(0, Math.min(1, (pos.getY(i) + length * 0.5) / length)); // 0 base -> 1 tip (clamped so Math.pow never returns NaN!)
    // Natural pointed ovate botanical silhouette
    const env = Math.sin(Math.pow(v, 0.78) * Math.PI);
    const x = u * (width * 0.5) * env;
    const y = v * length;
    // Gentle backward arch + subtle central trough fold
    const z = -v * v * length * 0.28 + Math.abs(u) * 0.08 * env;
    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, leafMat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function makeSkyTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0.0, '#7ab0d1');
  g.addColorStop(0.36, '#cfe2d8');
  g.addColorStop(0.68, '#f6e4bc');
  g.addColorStop(1.0, '#8d815a');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 512, 256);
  // Soft sunlit glow upper-right
  const sg = ctx.createRadialGradient(380, 74, 8, 380, 74, 150);
  sg.addColorStop(0, 'rgba(255, 250, 224, 0.85)');
  sg.addColorStop(0.45, 'rgba(255, 236, 180, 0.30)');
  sg.addColorStop(1, 'rgba(255, 236, 180, 0.0)');
  ctx.fillStyle = sg;
  ctx.fillRect(0, 0, 512, 256);
  return new THREE.CanvasTexture(c);
}

// -----------------------------------------------------------------------------
// Build Sunlit Naturalistic Terrarium (Rich Procedural PBR, Zero External CDNs)
// -----------------------------------------------------------------------------
function initTerrarium() {
  const wrap = $('terrarium-wrap');
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.94;
  wrap.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  daySkyBg = makeSkyTexture();
  scene.background = daySkyBg;
  scene.fog = new THREE.FogExp2(0xdccda4, 0.017);

  // Subtle procedural IBL reflections (keeps rich contrast while glass, dew, eyes & wings glint!)
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.24;
  pmrem.dispose();

  camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 90);
  camera.position.set(0.8, 6.2, 10.6);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.target.set(0, 0.5, 0);
  controls.minDistance = 2.6;
  controls.maxDistance = 19.0;
  controls.maxPolarAngle = Math.PI * 0.47;

  // Golden-hour natural 3-point lighting (smoothly interpolates to moonlit darkness!)
  hemiLight = new THREE.HemisphereLight(0xfef3c8, 0x2a3320, 0.78);
  scene.add(hemiLight);
  sunLight = new THREE.DirectionalLight(0xffebc0, 2.15);
  sunLight.position.set(9, 13, 6);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 2;
  sunLight.shadow.camera.far = 36;
  const sc = 11;
  sunLight.shadow.camera.left = -sc; sunLight.shadow.camera.right = sc;
  sunLight.shadow.camera.top = sc; sunLight.shadow.camera.bottom = -sc;
  sunLight.shadow.bias = -0.0005;
  scene.add(sunLight);

  fillLight = new THREE.DirectionalLight(0xbde0ff, 0.62);
  fillLight.position.set(-7, 5, -6);
  scene.add(fillLight);
  rimLight = new THREE.DirectionalLight(0xffd79a, 0.65);
  rimLight.position.set(-4, 4, -9);
  scene.add(rimLight);

  // Rich bumped soil ground dish (flat where flies walk so feet stay planted!)
  const soil = makeSoilTextures();
  soilBumpShared = soil.bumpMap;
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(ARENA_R + 0.8, 72),
    new THREE.MeshStandardMaterial({ map: soil.map, bumpMap: soil.bumpMap, bumpScale: 0.16, roughness: 0.94, metalness: 0.02 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);
  groundMesh = ground;

  // Walnut wooden base rim + moss ring + subtle glass dish wall
  const barkTex = makeBarkTexture();
  const woodRim = new THREE.Mesh(
    new THREE.TorusGeometry(ARENA_R + 0.65, 0.52, 20, 84),
    new THREE.MeshStandardMaterial({ map: barkTex, color: 0x6b4e34, roughness: 0.82, metalness: 0.05 })
  );
  woodRim.rotation.x = Math.PI / 2;
  woodRim.position.y = 0.06;
  woodRim.receiveShadow = true;
  woodRim.castShadow = true;
  scene.add(woodRim);

  const glassWall = new THREE.Mesh(
    new THREE.CylinderGeometry(ARENA_R + 0.62, ARENA_R + 0.62, 1.35, 72, 1, true),
    new THREE.MeshPhysicalMaterial({
      color: 0xeef8f4, roughness: 0.05, metalness: 0.08,
      clearcoat: 1.0, clearcoatRoughness: 0.05,
      transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false,
    })
  );
  glassWall.position.y = 0.72;
  scene.add(glassWall);

  const glassLip = new THREE.Mesh(
    new THREE.TorusGeometry(ARENA_R + 0.62, 0.045, 12, 72),
    new THREE.MeshPhysicalMaterial({
      color: 0xffffff, roughness: 0.04, metalness: 0.18,
      clearcoat: 1.0, clearcoatRoughness: 0.04, transparent: true, opacity: 0.42,
    })
  );
  glassLip.rotation.x = Math.PI / 2;
  glassLip.position.y = 1.40;
  scene.add(glassLip);

  // Photorealistic sliced ripe peach (radial flesh + furrowed pit + glistening nectar drops!)
  const peachGroup = new THREE.Group();
  peachGroup.position.set(PEACH_POS.x, 0, PEACH_POS.y);
  const peachTex = makePeachTexture();
  peachTexShared = peachTex;
  const peachBody = new THREE.Mesh(
    new THREE.CylinderGeometry(PEACH_R * 0.74, PEACH_R * 0.88, 0.24, 40),
    [
      new THREE.MeshStandardMaterial({ color: 0xd96136, roughness: 0.52 }),
      new THREE.MeshStandardMaterial({ map: peachTex, roughness: 0.34, metalness: 0.04 }),
      new THREE.MeshStandardMaterial({ color: 0xb54026, roughness: 0.7 }),
    ]
  );
  peachBody.position.y = 0.08;
  peachBody.receiveShadow = true;
  peachBody.castShadow = true;
  peachGroup.add(peachBody);
  // Sculpted furrowed mahogany peach pit
  const pit = new THREE.Mesh(
    makeBumpyRock(0.32, 3.7, 0.44),
    new THREE.MeshStandardMaterial({ color: 0x6c3520, bumpMap: soil.bumpMap, bumpScale: 0.06, roughness: 0.65 })
  );
  pit.position.set(0.10, 0.20, -0.04);
  pit.castShadow = true;
  peachGroup.add(pit);
  // Glistening nectar droplets
  const dropMat = new THREE.MeshPhysicalMaterial({
    color: 0xfff3a8, roughness: 0.04, metalness: 0.06,
    clearcoat: 1.0, clearcoatRoughness: 0.04, transparent: true, opacity: 0.84,
  });
  [[-0.58, 0.34, 0.075], [0.55, 0.45, 0.062], [-0.25, -0.62, 0.068], [0.68, -0.35, 0.055], [-0.72, -0.15, 0.05], [0.28, 0.72, 0.048], [-0.46, 0.76, 0.042], [0.82, 0.18, 0.044], [-0.12, 0.88, 0.040]].forEach(([dx, dz, r]) => {
    const dr = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 10), dropMat);
    dr.scale.set(1.2, 0.55, 1.0);
    dr.position.set(dx, 0.21, dz);
    peachGroup.add(dr);
  });
  peachAromaRing = new THREE.Mesh(
    new THREE.RingGeometry(PEACH_R * 0.88, PEACH_R * 1.12, 48),
    new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.10, side: THREE.DoubleSide })
  );
  peachAromaRing.rotation.x = -Math.PI / 2;
  peachAromaRing.position.y = 0.018;
  peachGroup.add(peachAromaRing);
  peachMemAura = new THREE.Mesh(
    new THREE.RingGeometry(PEACH_R * 1.02, PEACH_R * 1.18, 40),
    new THREE.MeshBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  peachMemAura.rotation.x = -Math.PI / 2;
  peachMemAura.position.y = 0.024;
  peachGroup.add(peachMemAura);
  scene.add(peachGroup);

  // Organic bitter mold patch (bumpy dark cushion + teal-grey spore tufts)
  const bitterGroup = new THREE.Group();
  bitterGroup.position.set(BITTER_POS.x, 0, BITTER_POS.y);
  const moldBase = new THREE.Mesh(
    makeBumpyRock(BITTER_R * 0.72, 9.1, 0.18),
    new THREE.MeshStandardMaterial({ color: 0x343f34, bumpMap: soil.bumpMap, bumpScale: 0.10, roughness: 0.96 })
  );
  moldBase.position.y = 0.03;
  moldBase.receiveShadow = true;
  moldBase.castShadow = true;
  bitterGroup.add(moldBase);
  for (let i = 0; i < 9; i++) {
    const a = (i / 9) * Math.PI * 2 + 0.2;
    const rr = i < 6 ? 0.44 : 0.18;
    const puff = new THREE.Mesh(
      makeBumpyRock(0.18 + (i % 3) * 0.05, i * 2.3, 0.50),
      new THREE.MeshStandardMaterial({ color: i % 2 === 0 ? 0x526b5c : 0x3e4f43, roughness: 0.98 })
    );
    puff.position.set(Math.cos(a) * rr, 0.08, Math.sin(a) * rr);
    puff.castShadow = true;
    bitterGroup.add(puff);
  }
  moldMemAura = new THREE.Mesh(
    new THREE.RingGeometry(BITTER_R * 0.88, BITTER_R * 1.04, 40),
    new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  moldMemAura.rotation.x = -Math.PI / 2;
  moldMemAura.position.y = 0.024;
  bitterGroup.add(moldMemAura);
  scene.add(bitterGroup);

  // Falling rain streak line-segments + ground splash ripples (hidden until #act-rain toggled!)
  const rN = 240;
  const rPos = new Float32Array(rN * 6);
  rainVel = new Float32Array(rN);
  for (let i = 0; i < rN; i++) {
    const a = Math.random() * Math.PI * 2;
    const rr = Math.sqrt(Math.random()) * ARENA_R;
    const rx = Math.cos(a) * rr;
    const ry = Math.random() * 7.5;
    const rz = Math.sin(a) * rr;
    rPos[i * 6] = rx; rPos[i * 6 + 1] = ry; rPos[i * 6 + 2] = rz;
    rPos[i * 6 + 3] = rx - 0.04; rPos[i * 6 + 4] = ry - 0.36; rPos[i * 6 + 5] = rz;
    rainVel[i] = 7.5 + Math.random() * 3.8;
  }
  const rGeo = new THREE.BufferGeometry();
  rGeo.setAttribute('position', new THREE.BufferAttribute(rPos, 3));
  rainLines = new THREE.LineSegments(
    rGeo,
    new THREE.LineBasicMaterial({ color: 0xcbeeff, transparent: true, opacity: 0.56, depthWrite: false })
  );
  rainLines.visible = false;
  scene.add(rainLines);

  rainRipples = [];
  for (let i = 0; i < 6; i++) {
    const rpMesh = new THREE.Mesh(
      new THREE.RingGeometry(0.14, 0.21, 24),
      new THREE.MeshBasicMaterial({ color: 0xdff6ff, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
    );
    rpMesh.rotation.x = -Math.PI / 2;
    rpMesh.position.y = 0.028;
    rpMesh.visible = false;
    scene.add(rpMesh);
    rainRipples.push({ mesh: rpMesh, t: Math.random(), dur: 0.55 + Math.random() * 0.25 });
  }

  // Subtle warm volumetric sunbeam shafts descending from sunLight direction
  sunbeamGroup = new THREE.Group();
  sunbeamMats = [];
  const beamTex = makeSunbeamTexture();
  [
    { x: 1.5, y: 4.1, z: 0.9, rx: 0.44, rz: -0.56, rt: 0.85, rb: 2.45, h: 9.4, op: 0.075 },
    { x: -1.4, y: 3.9, z: -0.2, rx: 0.42, rz: -0.54, rt: 0.65, rb: 1.95, h: 9.0, op: 0.055 },
  ].forEach((b) => {
    const mat = new THREE.MeshBasicMaterial({
      map: beamTex, color: 0xfff3c4, transparent: true, opacity: b.op,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
    });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(b.rt, b.rb, b.h, 24, 1, true), mat);
    shaft.position.set(b.x, b.y, b.z);
    shaft.rotation.set(b.rx, 0, b.rz);
    sunbeamGroup.add(shaft);
    sunbeamMats.push({ mat, baseOp: b.op });
  });
  scene.add(sunbeamGroup);

  // Natural bumped river pebbles & multi-tuft mossy cushions
  const stoneMats = [
    new THREE.MeshStandardMaterial({ color: 0x8b867a, bumpMap: soil.bumpMap, bumpScale: 0.05, roughness: 0.78 }),
    new THREE.MeshStandardMaterial({ color: 0x736e66, bumpMap: soil.bumpMap, bumpScale: 0.05, roughness: 0.84 }),
    new THREE.MeshStandardMaterial({ color: 0x9b9282, bumpMap: soil.bumpMap, bumpScale: 0.04, roughness: 0.72 }),
  ];
  const mossMats = [
    new THREE.MeshStandardMaterial({ color: 0x4b6b31, bumpMap: soil.bumpMap, bumpScale: 0.14, roughness: 0.96 }),
    new THREE.MeshStandardMaterial({ color: 0x5c7e38, bumpMap: soil.bumpMap, bumpScale: 0.14, roughness: 0.95 }),
  ];
  const propSpots = [
    [-4.8, -2.5, 0.72, 'pebble'], [4.9, 1.9, 0.82, 'pebble'], [-1.1, -4.9, 0.60, 'pebble'],
    [1.8, 4.9, 0.85, 'moss'], [-4.7, 3.3, 0.95, 'moss'], [4.3, -4.2, 1.05, 'moss'],
    [-3.6, -4.2, 0.90, 'moss'], [5.4, -0.4, 0.56, 'pebble'], [-5.5, 0.4, 0.62, 'pebble'],
    [0.8, -5.1, 0.80, 'moss'], [3.9, -2.8, 0.42, 'pebble'], [-3.9, -2.8, 0.48, 'pebble'],
  ];
  propSpots.forEach(([x, z, s, kind], idx) => {
    const m = new THREE.Mesh(
      makeBumpyRock(s * 0.65, idx * 4.1 + 1.0, kind === 'pebble' ? 0.36 : 0.44),
      kind === 'pebble' ? stoneMats[idx % stoneMats.length] : mossMats[idx % mossMats.length]
    );
    m.position.set(x, s * 0.07, z);
    m.rotation.y = x * 0.7 + z;
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
    // Delicate macro grass/clover blades around moss cushions for richer ground detail
    if (kind === 'moss') {
      const bladeMat = new THREE.MeshStandardMaterial({
        color: idx % 2 === 0 ? 0x67943f : 0x527b32, roughness: 0.68, side: THREE.DoubleSide,
      });
      for (let b = 0; b < 6; b++) {
        const ba = (b / 6) * Math.PI * 2 + idx * 0.7;
        const br = s * (0.28 + (b % 3) * 0.14);
        const bh = 0.24 + (b % 3) * 0.12;
        const blade = new THREE.Mesh(new THREE.ConeGeometry(0.032, bh, 4), bladeMat);
        blade.position.set(x + Math.cos(ba) * br, bh * 0.45 + 0.05, z + Math.sin(ba) * br);
        blade.rotation.set((Math.random() - 0.5) * 0.36, ba, (Math.random() - 0.5) * 0.36);
        blade.castShadow = true;
        scene.add(blade);
      }
    }
  });

  // Fallen gnarled bark twigs near edge
  const twigMat = new THREE.MeshStandardMaterial({ map: barkTex, roughness: 0.88 });
  [
    [new THREE.Vector3(-4.2, 0.11, -3.5), new THREE.Vector3(-2.8, 0.15, -4.1), new THREE.Vector3(-1.8, 0.09, -3.9)],
    [new THREE.Vector3(3.6, 0.10, 3.7), new THREE.Vector3(4.5, 0.17, 2.8), new THREE.Vector3(5.0, 0.09, 1.8)],
  ].forEach((pts) => {
    const curve = new THREE.CatmullRomCurve3(pts);
    const twig = new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.09, 8, false), twigMat);
    twig.castShadow = true;
    twig.receiveShadow = true;
    scene.add(twig);
  });

  // Tiny cream-capped forest micro-mushrooms nestled on back moss
  const capMat = new THREE.MeshStandardMaterial({ color: 0xe8d5b7, roughness: 0.55 });
  const stemMat = new THREE.MeshStandardMaterial({ color: 0xf4ece0, roughness: 0.75 });
  [[4.1, -4.0, 0.24, 0.42], [4.45, -3.85, 0.17, 0.28], [-3.7, -4.0, 0.20, 0.35]].forEach(([mx, mz, cr, sh]) => {
    const mg = new THREE.Group();
    mg.position.set(mx, 0.16, mz);
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(cr * 0.25, cr * 0.35, sh, 8), stemMat);
    stem.position.y = sh * 0.5;
    stem.castShadow = true;
    mg.add(stem);
    const cap = new THREE.Mesh(new THREE.SphereGeometry(cr, 12, 8, 0, Math.PI * 2, 0, Math.PI * 0.55), capMat);
    cap.position.y = sh * 0.92;
    cap.castShadow = true;
    mg.add(cap);
    scene.add(mg);
  });

  // Organic curved, veined botanical leaves clustered behind the terrarium (replaces flat rectangles!)
  const leafTex = makeLeafTexture();
  const leafMat = new THREE.MeshStandardMaterial({
    map: leafTex, roughness: 0.62, metalness: 0.02, side: THREE.DoubleSide,
  });
  const leafAngles = [-2.75, -2.42, -2.18, -1.85, -1.58, -1.32, -1.02, -0.78, -0.45];
  leafAngles.forEach((ang, i) => {
    const w = 1.15 + (i % 3) * 0.32;
    const h = 2.5 + (i % 4) * 0.55;
    const leaf = makeCurvedLeaf(w, h, leafMat);
    const r = ARENA_R + 0.72 + (i % 2) * 0.18;
    leaf.position.set(Math.cos(ang) * r, 0.05, Math.sin(ang) * r);
    leaf.lookAt(0, 0.4, 0);
    leaf.rotateX(-0.32 - (i % 3) * 0.10);
    leaf.rotateZ(((i % 2 === 0 ? 1 : -1) * 0.12));
    scene.add(leaf);
  });

  // Dewdrops sparkling lightly on moss
  const dewMat = new THREE.MeshPhysicalMaterial({
    color: 0xe6f9ff, roughness: 0.03, metalness: 0.08,
    clearcoat: 1.0, clearcoatRoughness: 0.03, transparent: true, opacity: 0.80,
  });
  [[-4.5, 0.28, 3.1], [-4.8, 0.26, 3.45], [1.7, 0.25, 4.7], [0.9, 0.25, -5.0], [-3.4, 0.27, -4.1]].forEach(([dx, dy, dz]) => {
    const dw = new THREE.Mesh(new THREE.SphereGeometry(0.055, 10, 10), dewMat);
    dw.scale.set(1.15, 0.7, 1.15);
    dw.position.set(dx, dy, dz);
    scene.add(dw);
  });

  // Eggs container (pearly translucent Drosophila eggs laid on peach by mated female!)
  eggsGroup = new THREE.Group();
  scene.add(eggsGroup);

  // Brood container (L1/L2/L3 peristaltic larvae, darkening puparia, and newly eclosed young flies!)
  broodGroup = new THREE.Group();
  scene.add(broodGroup);

  // Subtle sunlit pollen/dust motes floating lazily in air
  const moteCount = 90;
  const motePos = new Float32Array(moteCount * 3);
  for (let i = 0; i < moteCount; i++) {
    const a = Math.random() * Math.PI * 2;
    const r = Math.random() * (ARENA_R + 1.5);
    motePos[i * 3] = Math.cos(a) * r;
    motePos[i * 3 + 1] = 0.4 + Math.random() * 4.5;
    motePos[i * 3 + 2] = Math.sin(a) * r;
  }
  const moteGeo = new THREE.BufferGeometry();
  moteGeo.setAttribute('position', new THREE.BufferAttribute(motePos, 3));
  dustMotes = new THREE.Points(
    moteGeo,
    new THREE.PointsMaterial({
      color: 0xfef3c7, map: makeSoftMoteTexture(), size: 0.24,
      transparent: true, opacity: 0.62, alphaTest: 0.01,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  scene.add(dustMotes);

  // Active dust puff (when user or Auto-Life drops dust)
  dustGroup = new THREE.Group();
  for (let i = 0; i < 18; i++) {
    const d = new THREE.Mesh(
      new THREE.SphereGeometry(0.14 + Math.random() * 0.14, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0xe7d8b1, transparent: true, opacity: 0.0 })
    );
    d.userData.off = new THREE.Vector3((Math.random() - 0.5) * 1.4, Math.random() * 1.0, (Math.random() - 0.5) * 1.4);
    dustGroup.add(d);
  }
  scene.add(dustGroup);

  // Biologically realistic looming predator shadows (descending hand, dragonfly, jumping spider)
  predShadowTextures.hand = makePredatorShadowTex('hand');
  predShadowTextures.dragonfly = makePredatorShadowTex('dragonfly');
  predShadowTextures.spider = makePredatorShadowTex('spider');
  predatorGroup = new THREE.Group();
  predatorShadow = new THREE.Mesh(
    new THREE.PlaneGeometry(4.8, 4.8),
    new THREE.MeshBasicMaterial({
      map: predShadowTextures.hand, transparent: true, opacity: 0.0,
      depthWrite: false, side: THREE.DoubleSide,
    })
  );
  predatorShadow.rotation.x = -Math.PI / 2;
  predatorShadow.position.y = 0.042;
  scene.add(predatorShadow);

  // Faint cVA pheromone mist ring around mated female
  cvaMistMesh = new THREE.Mesh(
    new THREE.RingGeometry(0.55, 1.45, 36),
    new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  cvaMistMesh.rotation.x = -Math.PI / 2;
  cvaMistMesh.position.y = 0.05;
  scene.add(cvaMistMesh);

  // Load dimorphic Male + Female PBR fly models from shared rigged GLB
  const loader = new GLTFLoader();
  loader.load('./assets/neuromechfly_rigged.glb', (gltf) => {
    flyTemplateModel = gltf.scene;
    setupFlyModel(male, gltf.scene.clone(true), 'male');
    setupFlyModel(female, gltf.scene.clone(true), 'female');
    toast('Both PBR flies in terrarium — real connectomes firing!');
  });

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    resizeBrainCanvas();
    if (synapseScope) synapseScope.resize();
  });
}

function setupFlyModel(fly, model, sex) {
  const isMale = sex === 'male';
  const root = new THREE.Group();
  // Distinct real Drosophila sexual dimorphism (all 4 anatomical cues!):
  // 1. Body size: Male smaller (~2.0-2.5 mm), Female larger & plumper (~2.5-3.0 mm)
  // 2. Abdomen pattern: Male solid glossy black rear cap (4-6); Female alternating tan/dark stripes
  // 3. Abdomen tip shape: Male shorter blunt/rounded; Female longer tapered/pointed (ovipositor)
  // 4. Sex combs: Male-only dark bristle row on front first tarsal segment (lf_tarsus1 / rf_tarsus1)
  model.scale.setScalar(isMale ? 0.54 : 0.65);
  model.position.set(0, 0.06, 0);
  // Subtle ground halo ring sized cleanly to exact GLB footprint
  const halo = new THREE.Mesh(
    new THREE.RingGeometry(isMale ? 0.72 : 0.86, isMale ? 0.79 : 0.94, 32),
    new THREE.MeshBasicMaterial({ color: isMale ? 0x38bdf8 : 0xfb7185, transparent: true, opacity: 0.30, side: THREE.DoubleSide, depthWrite: false })
  );
  halo.rotation.x = -Math.PI / 2;
  halo.position.y = 0.025;
  root.add(halo);

  model.traverse((obj) => {
    if (obj.name) {
      fly.joints[obj.name] = obj;
      fly.restQuats[obj.name] = obj.quaternion.clone();
    }
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      const baseMat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.34, metalness: 0.02 });
      const nm = obj.name || '';
      if (nm.includes('_eye')) {
        baseMat.color.setHex(0xb91c1c);
        baseMat.emissive.setHex(0x450a0a);
        baseMat.emissiveIntensity = 0.22;
        baseMat.roughness = 0.14;
        baseMat.clearcoat = 0.65;
        baseMat.clearcoatRoughness = 0.18;
      } else if (nm.includes('_wing')) {
        obj.castShadow = false;
        obj.receiveShadow = false;
        baseMat.color.setHex(0xeef8ff);
        baseMat.transparent = true;
        baseMat.opacity = 0.44;
        baseMat.depthWrite = false;
        baseMat.side = THREE.DoubleSide;
        baseMat.roughness = 0.14;
        baseMat.clearcoat = 0.85;
        baseMat.clearcoatRoughness = 0.12;
      } else if (isMale && (nm.includes('abdomen4') || nm.includes('abdomen5') || nm.includes('abdomen6'))) {
        baseMat.color.setHex(0x13100d); // glossy solid black male rear cap
        baseMat.roughness = 0.24;
        baseMat.clearcoat = 0.42;
      } else if (!isMale && (nm.includes('abdomen2') || nm.includes('abdomen4') || nm.includes('abdomen6'))) {
        baseMat.color.setHex(0x3a2415); // female narrow dark tergite bands
        baseMat.roughness = 0.34;
        baseMat.clearcoat = 0.35;
      } else if (!isMale && (nm.includes('abdomen1') || nm.includes('abdomen3') || nm.includes('abdomen5'))) {
        baseMat.color.setHex(0xd49c54); // warm golden-tan female stripes
        baseMat.roughness = 0.30;
        baseMat.clearcoat = 0.35;
      } else if (isMale && (nm.includes('lf_tarsus1') || nm.includes('rf_tarsus1'))) {
        baseMat.color.setHex(0x14100d); // male-only dark sex comb region
        baseMat.roughness = 0.30;
      } else if (nm.includes('head') || nm.includes('thorax') || nm.includes('abdomen')) {
        baseMat.color.setHex(isMale ? 0xa86b2c : 0xbd803b);
        baseMat.roughness = 0.32;
        baseMat.clearcoat = 0.45;
        baseMat.clearcoatRoughness = 0.25;
      } else {
        baseMat.color.setHex(isMale ? 0x6b4320 : 0x7c4e24);
        baseMat.roughness = 0.42;
      }
      obj.material = baseMat;
    }
  });

  // Anatomical abdomen silhouette sculpting (exact GLB nodes: c_abdomen12/3/4/5/6)
  if (isMale) {
    if (fly.joints.c_abdomen5) fly.joints.c_abdomen5.scale.set(0.95, 1.06, 1.04); // shorter blunt cap
    if (fly.joints.c_abdomen6) fly.joints.c_abdomen6.scale.set(0.78, 1.12, 1.12); // rounded end
    // Tiny visible 3D sex-comb bristle bars on front first tarsi
    const combMat = new THREE.MeshStandardMaterial({ color: 0x0b0806, roughness: 0.4 });
    ['lf_tarsus1', 'rf_tarsus1'].forEach((tName) => {
      const jt = fly.joints[tName];
      if (!jt) return;
      const comb = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.025, 0.025), combMat);
      comb.position.set(0.02, 0.02, tName.startsWith('l') ? 0.025 : -0.025);
      jt.add(comb);
    });
  } else {
    if (fly.joints.c_abdomen3) fly.joints.c_abdomen3.scale.set(1.06, 1.14, 1.14); // plumper egg-bearing belly
    if (fly.joints.c_abdomen4) fly.joints.c_abdomen4.scale.set(1.05, 1.08, 1.08);
    if (fly.joints.c_abdomen6) fly.joints.c_abdomen6.scale.set(1.22, 0.78, 0.78); // tapered pointed ovipositor tip
  }

  root.add(model);
  root.position.set(fly.x, 0, fly.z);
  fly.root = root;
  fly.model = model;
  scene.add(root);
}

// -----------------------------------------------------------------------------
// Live 3D Dual-Brain Glass Window Renderer
// -----------------------------------------------------------------------------
function initBrainCanvas() {
  const cv = $('brain-3d-canvas');
  bRenderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
  bRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  bScene = new THREE.Scene();
  bCamera = new THREE.PerspectiveCamera(40, 2.0, 0.1, 30);
  bCamera.position.set(0, 0.4, 4.4);
  bControls = new OrbitControls(bCamera, cv);
  bControls.enableDamping = true;
  bControls.dampingFactor = 0.08;
  bControls.minDistance = 1.6;
  bControls.maxDistance = 8.5;
  bControls.target.set(0, 0, 0);
  resizeBrainCanvas();
}

function resizeBrainCanvas() {
  if (!bRenderer) return;
  const cv = $('brain-3d-canvas');
  const w = cv.clientWidth || 290;
  const h = cv.clientHeight || 158;
  bRenderer.setSize(w, h, false);
  bCamera.aspect = w / h;
  bCamera.updateProjectionMatrix();
}

const ROLE_COLORS = [
  [0.24, 0.32, 0.40], // 0 relay
  [0.22, 0.74, 0.97], // 1 vision/LC10a/DNa02
  [0.18, 0.83, 0.75], // 2 song / JO-B
  [0.98, 0.75, 0.14], // 3 P1 / SAG / pC1a / vpoEN
  [0.96, 0.62, 0.04], // 4 cVA / mAL / aIPg
  [0.98, 0.44, 0.52], // 5 escape / bitter / DNp13
  [0.29, 0.87, 0.50], // 6 sugar / MN9 / vpoDN / oviDN
  [0.65, 0.55, 0.98], // 7 grooming / aDN
];

function buildBrainCloud(info, offsetX) {
  const n = info.nNeurons;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(info.pos3d, 3));
  const base = new Float32Array(n * 3);
  const cur = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const rt = info.roleTag[i] || 0;
    const c = ROLE_COLORS[rt] || ROLE_COLORS[0];
    base[i * 3] = c[0] * 0.30;
    base[i * 3 + 1] = c[1] * 0.30;
    base[i * 3 + 2] = c[2] * 0.30;
    cur[i * 3] = base[i * 3];
    cur[i * 3 + 1] = base[i * 3 + 1];
    cur[i * 3 + 2] = base[i * 3 + 2];
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cur, 3));
  const mat = new THREE.PointsMaterial({
    size: 0.044, vertexColors: true, transparent: true, opacity: 0.80,
    blending: THREE.NormalBlending, depthWrite: false,
  });
  const pts = new THREE.Points(geo, mat);
  pts.position.x = offsetX;
  bScene.add(pts);
  return { pts, base, cur };
}

function flashSpikes(cloud, base, cur, spikes, isMale) {
  if (!cloud) return;
  for (let i = 0; i < cur.length; i++) {
    cur[i] = cur[i] * 0.78 + base[i] * 0.22;
  }
  // Calm, tinted spike pulses (no blinding white additive blow-out in the small window!)
  const hiR = isMale ? 0.44 : 0.96;
  const hiG = isMale ? 0.82 : 0.56;
  const hiB = isMale ? 0.98 : 0.70;
  for (let k = 0; k < spikes.length; k++) {
    const i = spikes[k];
    const p = i * 3;
    if (p + 2 < cur.length) {
      cur[p] = hiR; cur[p + 1] = hiG; cur[p + 2] = hiB;
    }
  }
  cloud.geometry.attributes.color.needsUpdate = true;
}

// -----------------------------------------------------------------------------
// Web Worker Bridge (Real Dual EM Connectomes!)
// -----------------------------------------------------------------------------
const MAX_BEAMS = 110;
function createBeamPool(parentPts, pos3d) {
  const pos = new Float32Array(MAX_BEAMS * 2 * 3);
  const col = new Float32Array(MAX_BEAMS * 2 * 3);
  const baseCol = new Float32Array(MAX_BEAMS * 3);
  const life = new Float32Array(MAX_BEAMS);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const mat = new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.62,
    blending: THREE.NormalBlending, depthWrite: false,
  });
  const lines = new THREE.LineSegments(geo, mat);
  lines.frustumCulled = false;
  parentPts.add(lines);
  return { lines, pos, col, baseCol, life, ptr: 0, pos3d };
}

function spawnBrainBeams(pool, edges, isMale) {
  if (!pool || !edges || edges.length < 3) return;
  const p3 = pool.pos3d;
  for (let idx = 0; idx + 2 < edges.length; idx += 3) {
    const pre = edges[idx], post = edges[idx + 1], sign = edges[idx + 2];
    const p0 = pre * 3, p1 = post * 3;
    if (p0 + 2 >= p3.length || p1 + 2 >= p3.length) continue;
    const k = pool.ptr;
    pool.ptr = (pool.ptr + 1) % MAX_BEAMS;
    pool.pos[k * 6] = p3[p0]; pool.pos[k * 6 + 1] = p3[p0 + 1]; pool.pos[k * 6 + 2] = p3[p0 + 2];
    pool.pos[k * 6 + 3] = p3[p1]; pool.pos[k * 6 + 4] = p3[p1 + 1]; pool.pos[k * 6 + 5] = p3[p1 + 2];
    // Calm pathway-tinted firing beams: cyan/rose-gold excitatory, soft violet inhibitory
    const r = sign < 0 ? 0.68 : (isMale ? 0.28 : 0.96);
    const g = sign < 0 ? 0.42 : (isMale ? 0.78 : 0.58);
    const b = sign < 0 ? 0.95 : (isMale ? 0.98 : 0.46);
    pool.baseCol[k * 3] = r; pool.baseCol[k * 3 + 1] = g; pool.baseCol[k * 3 + 2] = b;
    pool.life[k] = 1.0;
  }
  pool.lines.geometry.attributes.position.needsUpdate = true;
}

function decayBrainBeams(pool, dt) {
  if (!pool) return;
  const col = pool.col, base = pool.baseCol, life = pool.life;
  for (let k = 0; k < MAX_BEAMS; k++) {
    if (life[k] <= 0.0) continue;
    life[k] = Math.max(0.0, life[k] - dt * 2.2);
    const l = life[k];
    const r = base[k * 3] * l, g = base[k * 3 + 1] * l, b = base[k * 3 + 2] * l;
    col[k * 6] = r; col[k * 6 + 1] = g; col[k * 6 + 2] = b;
    col[k * 6 + 3] = r * 0.45; col[k * 6 + 4] = g * 0.45; col[k * 6 + 5] = b * 0.45;
    if (l === 0) {
      pool.pos[k * 6] = pool.pos[k * 6 + 3] = 0;
      pool.pos[k * 6 + 1] = pool.pos[k * 6 + 4] = 0;
      pool.pos[k * 6 + 2] = pool.pos[k * 6 + 5] = 0;
    }
  }
  pool.lines.geometry.attributes.position.needsUpdate = true;
  pool.lines.geometry.attributes.color.needsUpdate = true;
}

function initBrainWorker() {
  worker = new Worker(new URL('./dualBrainWorker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (ev) => {
    const m = ev.data || {};
    if (m.type === 'ready') {
      fMeta = m.female; mMeta = m.male;
      const mb = buildBrainCloud(m.male, -1.35);
      const fb = buildBrainCloud(m.female, 1.35);
      mCloud = mb.pts; mBaseCol = mb.base; mCurCol = mb.cur;
      fCloud = fb.pts; fBaseCol = fb.base; fCurCol = fb.cur;
      mBeams = createBeamPool(mCloud, m.male.pos3d);
      fBeams = createBeamPool(fCloud, m.female.pos3d);
      brainsReady = true;
      $('brain-counts').textContent = `♂ ${m.male.nNeurons.toLocaleString()}n • ♀ ${m.female.nNeurons.toLocaleString()}n EM`;
      $('rt-pill').textContent = 'Brains: LIVE';
      toast('Live EM brains synced! Watch MaleCNS + FlyWire v783 interact.');
    } else if (m.type === 'tick') {
      mRates = m.male.rates;
      fRates = m.female.rates;
      lastTickMs = performance.now();
      $('rt-pill').textContent = `Brains: ${m.rt.toFixed(2)}× RT`;
      flashSpikes(mCloud, mBaseCol, mCurCol, m.male.spikes, true);
      flashSpikes(fCloud, fBaseCol, fCurCol, m.female.spikes, false);
      spawnBrainBeams(mBeams, m.male.edges, true);
      spawnBrainBeams(fBeams, m.female.edges, false);
      updateBrainMeters();
    } else if (m.type === 'error') {
      $('rt-pill').textContent = 'Brain Error';
      toast(`Brain worker error: ${m.message}`);
    }
  };
  worker.postMessage({
    cmd: 'init',
    femaleUrl: new URL('./assets/female_v783_gym_v10.bin', window.location.href).href,
    maleUrl: new URL('./assets/male_mcns_gym_v10.bin', window.location.href).href,
  });
}

function setBar(barId, txtId, val, maxVal) {
  const b = $(barId), t = $(txtId);
  if (b) b.style.width = `${Math.min(100, (Math.max(0, val) / maxVal) * 100).toFixed(1)}%`;
  if (t) t.textContent = Math.round(val);
}

function updateBrainMeters() {
  setBar('bm-lc10', 'vm-lc10', mRates.LC10a || 0, 180);
  setBar('bm-p1', 'vm-p1', mRates.P1_strict || 0, 120);
  setBar('bm-song', 'vm-song', Math.max(mRates.dPR1 || 0, mRates.vPR6 || 0), 120);
  setBar('bm-cva', 'vm-cva', mRates.DA1_lPN || 0, 180);
  setBar('bm-gf', 'vm-gf', mRates.GF || 0, 200);
  setBar('bm-mn9', 'vm-mn9', mRates.MN9 || 0, 120);

  setBar('bf-job', 'vf-job', fRates.JO_B || 0, 220);
  setBar('bf-pc1a', 'vf-pc1a', fRates.pC1a || 0, 120);
  setBar('bf-vpo', 'vf-vpo', fRates.vpoDN || 0, 80);
  setBar('bf-dnp13', 'vf-dnp13', fRates.DNp13 || 0, 80);
  setBar('bf-aipg', 'vf-aipg', fRates.aIPg || 0, 80);
  setBar('bf-mn9', 'vf-mn9', Math.max(fRates.MN9 || 0, fRates.oviDN || 0), 120);
}

// -----------------------------------------------------------------------------
// Procedural Graphics Helpers (Soft Motes, Sunbeam Shafts & Realistic Predator Shadows)
// -----------------------------------------------------------------------------
function makeSoftMoteTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0.0, 'rgba(255, 250, 224, 1.0)');
  g.addColorStop(0.35, 'rgba(254, 240, 178, 0.55)');
  g.addColorStop(1.0, 'rgba(254, 240, 178, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function makeSunbeamTexture() {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0.0, 'rgba(255, 245, 200, 0.0)');
  g.addColorStop(0.18, 'rgba(255, 245, 200, 0.92)');
  g.addColorStop(0.75, 'rgba(255, 240, 185, 0.35)');
  g.addColorStop(1.0, 'rgba(255, 240, 185, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 256);
  return new THREE.CanvasTexture(c);
}

function makePredatorShadowTex(kind) {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, 256, 256);
  ctx.fillStyle = '#070a08';
  ctx.strokeStyle = '#070a08';
  ctx.shadowColor = '#070a08';
  ctx.shadowBlur = 14;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (kind === 'hand') {
    // Organic feathered human hand shadow reaching in (no boxy wrist edge, smooth penumbra!)
    ctx.shadowBlur = 22;
    ctx.beginPath();
    // Smooth palm + tapered wrist fading downward
    ctx.moveTo(86, 232);
    ctx.quadraticCurveTo(80, 192, 80, 166);
    ctx.quadraticCurveTo(72, 152, 54, 134);
    ctx.quadraticCurveTo(44, 122, 56, 114);
    ctx.quadraticCurveTo(68, 112, 84, 132);
    // Index
    ctx.quadraticCurveTo(82, 88, 84, 62);
    ctx.quadraticCurveTo(88, 46, 98, 52);
    ctx.quadraticCurveTo(104, 62, 105, 112);
    // Middle
    ctx.quadraticCurveTo(109, 68, 114, 42);
    ctx.quadraticCurveTo(120, 28, 129, 40);
    ctx.quadraticCurveTo(132, 64, 131, 112);
    // Ring
    ctx.quadraticCurveTo(139, 76, 146, 54);
    ctx.quadraticCurveTo(154, 42, 161, 56);
    ctx.quadraticCurveTo(160, 86, 154, 120);
    // Pinky
    ctx.quadraticCurveTo(166, 96, 174, 80);
    ctx.quadraticCurveTo(182, 72, 186, 86);
    ctx.quadraticCurveTo(182, 114, 170, 148);
    // Outer palm edge down to tapered forearm
    ctx.quadraticCurveTo(168, 190, 156, 232);
    ctx.quadraticCurveTo(122, 248, 86, 232);
    ctx.closePath();
    ctx.fill();
    // Soft alpha fade over bottom wrist so it never clips hard
    const fade = ctx.createLinearGradient(0, 198, 0, 254);
    fade.addColorStop(0, 'rgba(0,0,0,0)');
    fade.addColorStop(1, 'rgba(0,0,0,1)');
    ctx.globalCompositeOperation = 'destination-out';
    ctx.shadowBlur = 0;
    ctx.fillStyle = fade;
    ctx.fillRect(0, 198, 256, 58);
    ctx.globalCompositeOperation = 'source-over';
  } else if (kind === 'dragonfly') {
    // Fast-overhead 4-wing dragonfly/wasp silhouette (heading = +Y / up)
    ctx.beginPath(); ctx.ellipse(128, 128, 10, 82, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(128, 56, 15, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(68, 88, 62, 16, -0.18, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(188, 88, 62, 16, 0.18, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(76, 122, 52, 14, 0.12, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(180, 122, 52, 14, -0.12, 0, Math.PI * 2); ctx.fill();
  } else {
    // Crouched 8-legged jumping spider silhouette lunging forward
    ctx.beginPath(); ctx.ellipse(128, 112, 22, 20, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(128, 154, 28, 34, 0, 0, Math.PI * 2); ctx.fill();
    const legPairs = [
      [[108, 104], [74, 72], [58, 42]],
      [[106, 114], [62, 102], [38, 88]],
      [[108, 126], [64, 142], [44, 162]],
      [[112, 136], [76, 174], [66, 204]],
    ];
    ctx.lineWidth = 8.5;
    legPairs.forEach((pts) => {
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineTo(pts[2][0], pts[2][1]);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(256 - pts[0][0], pts[0][1]);
      ctx.lineTo(256 - pts[1][0], pts[1][1]);
      ctx.lineTo(256 - pts[2][0], pts[2][1]);
      ctx.stroke();
    });
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

// Extra click-to-drop peach/mold patches + per-fly spatial MB memory rings
function updateDropButtons() {
  const s = $('act-sugar');
  const b = $('act-bitter');
  if (s) s.classList.toggle('arm-drop', world.dropTool === 'peach');
  if (b) b.classList.toggle('arm-drop', world.dropTool === 'mold');
}

function dropExtraPeach(x, z) {
  if (extraPeaches.length >= 4) {
    const old = extraPeaches.shift();
    scene.remove(old.mesh);
  }
  const r = 1.05;
  const g = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(r * 0.74, r * 0.88, 0.21, 32),
    [
      new THREE.MeshStandardMaterial({ color: 0xd96136, roughness: 0.54 }),
      new THREE.MeshStandardMaterial({ map: peachTexShared, roughness: 0.34, metalness: 0.04 }),
      new THREE.MeshStandardMaterial({ color: 0xb54026, roughness: 0.7 }),
    ]
  );
  body.position.y = 0.08; body.receiveShadow = true; body.castShadow = true;
  g.add(body);
  const pit = new THREE.Mesh(
    makeBumpyRock(0.20, 2.1 + dropSeq, 0.45),
    new THREE.MeshStandardMaterial({ color: 0x6c3520, roughness: 0.65 })
  );
  pit.position.set(0.06, 0.19, -0.02); pit.castShadow = true;
  g.add(pit);
  const aura = new THREE.Mesh(
    new THREE.RingGeometry(r * 0.94, r * 1.12, 32),
    new THREE.MeshBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  aura.rotation.x = -Math.PI / 2; aura.position.y = 0.024;
  g.add(aura);
  g.position.set(x, 0, z);
  scene.add(g);
  extraPeaches.push({ id: `p${dropSeq++}`, x, z, r, mesh: g, aura, mem: 0 });
}

function dropExtraMold(x, z) {
  if (extraMolds.length >= 4) {
    const old = extraMolds.shift();
    scene.remove(old.mesh);
  }
  const r = 0.95;
  const g = new THREE.Group();
  const base = new THREE.Mesh(
    makeBumpyRock(r * 0.72, 6.3 + dropSeq, 0.18),
    new THREE.MeshStandardMaterial({ color: 0x343f34, bumpMap: soilBumpShared, bumpScale: 0.10, roughness: 0.96 })
  );
  base.position.y = 0.03; base.receiveShadow = true; base.castShadow = true;
  g.add(base);
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + dropSeq * 0.4;
    const puff = new THREE.Mesh(
      makeBumpyRock(0.15 + (i % 2) * 0.04, i * 1.9 + dropSeq, 0.48),
      new THREE.MeshStandardMaterial({ color: i % 2 === 0 ? 0x526b5c : 0x3e4f43, roughness: 0.98 })
    );
    puff.position.set(Math.cos(a) * 0.32, 0.07, Math.sin(a) * 0.32);
    puff.castShadow = true;
    g.add(puff);
  }
  const aura = new THREE.Mesh(
    new THREE.RingGeometry(r * 0.90, r * 1.08, 32),
    new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false })
  );
  aura.rotation.x = -Math.PI / 2; aura.position.y = 0.024;
  g.add(aura);
  g.position.set(x, 0, z);
  scene.add(g);
  extraMolds.push({ id: `m${dropSeq++}`, x, z, r, mesh: g, aura, mem: 0 });
}

function nearestAnyPatch(mainPos, mainR, mainId, extras, x, z) {
  let best = { id: mainId, x: mainPos.x, z: mainPos.y, r: mainR, d: Math.hypot(x - mainPos.x, z - mainPos.y), extra: null };
  for (const p of extras) {
    const d = Math.hypot(x - p.x, z - p.z);
    if (d < best.d) best = { id: p.id, x: p.x, z: p.z, r: p.r, d, extra: p };
  }
  return best;
}

// -----------------------------------------------------------------------------
// World Events & Physics Simulation (Drives Sensory Hz -> Real Brains -> Behavior)
// -----------------------------------------------------------------------------
function triggerPredator() {
  if (world.predActive) return;
  world.predActive = true;
  world.predT = 0;
  world.predKind = PRED_CYCLE[predCycleIdx % PRED_CYCLE.length];
  predCycleIdx++;
  const a = Math.random() * Math.PI * 2;
  const dist = world.predKind === 'hand' ? 3.2 : 9.8;
  world.predStart.set(Math.cos(a) * dist, Math.sin(a) * dist);
  world.predEnd.set(-Math.cos(a) * dist, -Math.sin(a) * dist);
  world.predHeading = Math.atan2(world.predEnd.x - world.predStart.x, world.predEnd.y - world.predStart.y);
  if (predatorShadow && predShadowTextures[world.predKind]) {
    predatorShadow.material.map = predShadowTextures[world.predKind];
    predatorShadow.material.needsUpdate = true;
  }
  gymAudio.playLoomWhoosh(world.predKind);
  const label = world.predKind === 'hand'
    ? '✋ Descending hand shadow looming'
    : (world.predKind === 'dragonfly' ? '🪰 Dragonfly shadow diving overhead' : '🕷️ Jumping spider shadow lunging');
  if (male.mode === 'mount' && world.copTimer < COP_PHASE_A_S) {
    toast(`${label}! Phase A (<6 min bio) — male REFUSES to break off!`);
  } else if (male.mode === 'mount') {
    toast(`${label}! Phase B (post-transfer) — pair breaks off & flees!`);
  } else {
    toast(`${label} — watch LPLC2 → GF escape!`);
  }
}

function triggerDust() {
  world.dustActive = true;
  world.dustT = 0;
  // Sensory-only! Real BM_InOm + JO_groom -> aDN spikes trigger grooming (zero direct timer cheat!)
  world.dustSensTimer = 3.2;
  gymAudio.playFoley('dust');
  toast('💨 Sunlit dust puff on eyes/antennae — waiting for real aDN spikes to trigger grooming!');
}

function spawnEgg(customX = null, customZ = null) {
  if (eggMeshes.length >= 16) return;
  const eggGroup = new THREE.Group();
  const eggMat = new THREE.MeshStandardMaterial({
    color: 0xfffef2, emissive: 0x6b603c, emissiveIntensity: 0.16,
    roughness: 0.20, metalness: 0.04, transparent: true, opacity: 0.94,
  });
  // Real Drosophila egg: pearly ivory oval nestled ~halfway into soft peach flesh
  const shell = new THREE.Mesh(new THREE.SphereGeometry(0.068, 12, 10), eggMat);
  shell.scale.set(0.72, 0.72, 1.58);
  shell.rotation.x = -0.52; // tilted slightly upward out of the fruit
  shell.castShadow = true;
  eggGroup.add(shell);

  // Two signature white dorsal respiratory filaments ("breathing snorkels") rising above wet nectar!
  const filMat = new THREE.MeshStandardMaterial({
    color: 0xffffff, emissive: 0x444444, emissiveIntensity: 0.15, roughness: 0.35,
  });
  [-0.022, 0.022].forEach((ox) => {
    const fil = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.011, 0.15, 6), filMat);
    fil.position.set(ox, 0.09, -0.055);
    fil.rotation.z = ox < 0 ? 0.32 : -0.32;
    fil.rotation.x = -0.42;
    eggGroup.add(fil);
  });

  // Keep every deposited egg firmly inside the soft peach flesh right under ovipositor tip (~-1.0)
  let ex = customX !== null ? customX : (female.x - Math.sin(female.yaw) * 0.96);
  let ez = customZ !== null ? customZ : (female.z - Math.cos(female.yaw) * 0.96);
  const dxP = ex - PEACH_POS.x, dzP = ez - PEACH_POS.y;
  const dPeach = Math.hypot(dxP, dzP);
  if (dPeach > PEACH_R * 0.62) {
    ex = PEACH_POS.x + (dxP / dPeach) * (PEACH_R * 0.60);
    ez = PEACH_POS.y + (dzP / dPeach) * (PEACH_R * 0.60);
  }
  const ey = 0.205;
  eggGroup.position.set(ex, ey, ez);
  eggGroup.rotation.y = female.yaw + (Math.random() - 0.5) * 0.5;
  eggGroup.userData.bornT = 0;
  eggGroup.userData.ageS = 0;
  eggGroup.userData.hatchAt = 16 + Math.random() * 8;
  eggGroup.scale.setScalar(0.25); // smooth emerge pop!
  eggsGroup.add(eggGroup);
  eggMeshes.push(eggGroup);
  gymAudio.playFoley('egg');
  toast('🥚 Egg deposited in peach with twin dorsal breathing filaments (oviDN)!');
}

function createLarvaMesh() {
  const root = new THREE.Group();
  const bodyGroup = new THREE.Group();
  const segMat = new THREE.MeshStandardMaterial({
    color: 0xf7f2df, emissive: 0x5c5339, emissiveIntensity: 0.14,
    roughness: 0.28, metalness: 0.02, transparent: true, opacity: 0.92,
  });
  const radii = [0.044, 0.060, 0.069, 0.072, 0.069, 0.060, 0.045]; // head (+Z) -> tail (-Z)
  const zOffsets = [0.165, 0.115, 0.060, 0.000, -0.060, -0.115, -0.165];
  const segments = [];
  for (let i = 0; i < radii.length; i++) {
    const seg = new THREE.Mesh(new THREE.SphereGeometry(radii[i], 10, 8), segMat);
    seg.scale.set(0.95, 0.84, 1.18);
    seg.position.set(0, radii[i] * 0.65, zOffsets[i]);
    seg.castShadow = true;
    seg.userData.baseZ = zOffsets[i];
    bodyGroup.add(seg);
    segments.push(seg);
  }
  // Tiny dark chitin mouth hooks on anterior head segment
  const hookMat = new THREE.MeshStandardMaterial({ color: 0x1c140d, roughness: 0.35 });
  [-0.015, 0.015].forEach((ox) => {
    const hook = new THREE.Mesh(new THREE.ConeGeometry(0.009, 0.030, 5), hookMat);
    hook.rotation.x = Math.PI * 0.52;
    hook.position.set(ox, 0.026, 0.215);
    bodyGroup.add(hook);
  });
  // Pair of amber posterior spiracles on tail
  const spirMat = new THREE.MeshStandardMaterial({ color: 0x92400e, roughness: 0.35 });
  [-0.014, 0.014].forEach((ox) => {
    const sp = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.008, 0.022, 5), spirMat);
    sp.rotation.x = -Math.PI * 0.45;
    sp.position.set(ox, 0.038, -0.205);
    bodyGroup.add(sp);
  });
  root.add(bodyGroup);

  // Hidden ribbed amber barrel puparium (shown during 52–76 s metamorphosis)
  const pupaGroup = new THREE.Group();
  const pupaMat = new THREE.MeshStandardMaterial({
    color: 0xd9a13b, emissive: 0x452508, emissiveIntensity: 0.10, roughness: 0.42, metalness: 0.06,
  });
  const barrel = new THREE.Mesh(new THREE.SphereGeometry(0.115, 14, 10), pupaMat);
  barrel.scale.set(0.84, 0.78, 1.55);
  barrel.position.set(0, 0.075, 0);
  barrel.castShadow = true;
  pupaGroup.add(barrel);
  // Subtle darker transverse cuticle rings
  const ringMat = new THREE.MeshStandardMaterial({ color: 0x6b3a17, roughness: 0.55 });
  [-0.09, -0.03, 0.03, 0.09].forEach((rz) => {
    const rMesh = new THREE.Mesh(new THREE.TorusGeometry(0.094 - Math.abs(rz) * 0.18, 0.006, 6, 16), ringMat);
    rMesh.scale.set(0.95, 0.88, 1.0);
    rMesh.position.set(0, 0.075, rz);
    pupaGroup.add(rMesh);
  });
  // Anterior spiracle horns
  [-0.030, 0.030].forEach((ox) => {
    const horn = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.011, 0.055, 5), ringMat);
    horn.position.set(ox, 0.115, 0.145);
    horn.rotation.x = 0.55;
    horn.rotation.z = ox < 0 ? 0.35 : -0.35;
    pupaGroup.add(horn);
  });
  pupaGroup.visible = false;
  root.add(pupaGroup);

  return { root, bodyGroup, segments, pupaGroup, pupaMat };
}

function spawnLarva(x, z) {
  if (!broodGroup) return;
  const mesh = createLarvaMesh();
  const yaw = Math.random() * Math.PI * 2;
  mesh.root.position.set(x, 0.21, z);
  mesh.root.rotation.y = yaw;
  mesh.root.scale.setScalar(0.45);
  broodGroup.add(mesh.root);

  const pAng = Math.random() * Math.PI * 2;
  const pRad = Math.min(ARENA_R - 0.85, PEACH_R + 0.65 + Math.random() * 1.45);
  const lv = {
    ...mesh,
    x, z, yaw,
    ageS: 0,
    phase: Math.random() * Math.PI * 2,
    stage: 'L1',
    isLarva: true,
    isResident: false,
    sex: Math.random() < 0.5 ? 'male' : 'female',
    label: 'Developing Larva',
    maturity: 0.14,
    wanderAng: yaw,
    wanderCd: 1.4 + Math.random() * 1.6,
    pupaTarget: {
      x: Math.max(-ARENA_R + 0.85, Math.min(ARENA_R - 0.85, PEACH_POS.x + Math.cos(pAng) * pRad)),
      z: Math.max(-ARENA_R + 0.85, Math.min(ARENA_R - 0.85, PEACH_POS.y + Math.sin(pAng) * pRad)),
    },
  };
  mesh.root.traverse((obj) => { obj.userData.broodRef = lv; });
  larvae.push(lv);
  toast('🐛 L1 larva hatched on the peach! (Click it or the brood pill to peek at its brain)');
}

function spawnOffspringFly(x, z, yaw, inheritedRef = null) {
  if (!flyTemplateModel || !broodGroup) return;
  childCounter += 1;
  const isResident = firstbornChild === null;
  // Keep max 1 active non-resident sibling alongside the permanent Firstborn Resident (max 4 total flies!)
  if (!isResident) {
    const activeSibs = offspringFlies.filter((f) => !f.departing && !f.isResident);
    if (activeSibs.length >= 1) {
      activeSibs[0].departing = true;
      activeSibs[0].speed = 0.85;
      toast(`🪰 ${activeSibs[0].label} took flight to make room in the terrarium!`);
    }
  }
  const sex = inheritedRef ? inheritedRef.sex : (Math.random() < 0.5 ? 'male' : 'female');
  const isMale = sex === 'male';
  const model = flyTemplateModel.clone(true);
  const root = new THREE.Group();
  const baseScale = (isMale ? 0.54 : 0.65) * (isResident ? 0.90 : 0.84);
  model.scale.setScalar(baseScale);
  model.position.set(0, 0.06, 0);

  // Distinct unmistakable look for the Firstborn Roost Resident (classic Drosophila w^a apricot-eye golden variant + emerald halo!)
  if (isResident) {
    const rHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.62, 0.70, 32),
      new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.48, side: THREE.DoubleSide, depthWrite: false })
    );
    rHalo.rotation.x = -Math.PI / 2;
    rHalo.position.y = 0.028;
    root.add(rHalo);
  }

  const joints = {};
  const restQuats = {};
  const tintMats = [];
  const teneralColor = new THREE.Color(isResident ? 0xf6dc99 : 0xe5c16c);
  const targetColor = new THREE.Color(isResident ? 0xeab656 : (isMale ? 0xa86b2c : 0xbd803b));
  model.traverse((obj) => {
    if (obj.name) {
      joints[obj.name] = obj;
      restQuats[obj.name] = obj.quaternion.clone();
    }
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.material = obj.material.clone();
      const nm = obj.name || '';
      if (nm.includes('_eye')) {
        if (isResident) {
          obj.material.color.setHex(0xff7b00); // classic w^a bright amber-apricot eyes!
          obj.material.emissive.setHex(0x7c2d12);
          obj.material.emissiveIntensity = 0.34;
        } else {
          obj.material.color.setHex(0xb91c1c);
        }
        obj.material.roughness = 0.16;
      } else if (nm.includes('_wing')) {
        obj.castShadow = false;
        obj.receiveShadow = false;
        obj.material.color.setHex(isResident ? 0xcffafe : 0xf2faff);
        obj.material.transparent = true;
        obj.material.opacity = isResident ? 0.50 : 0.44;
        obj.material.depthWrite = false;
        obj.material.side = THREE.DoubleSide;
      } else if (nm.includes('head') || nm.includes('thorax') || nm.includes('abdomen')) {
        obj.material.color.copy(teneralColor);
        obj.material.roughness = 0.32;
        tintMats.push({ mat: obj.material, target: targetColor.clone() });
      } else {
        obj.material.color.setHex(isResident ? 0xa16207 : (isMale ? 0x7c5028 : 0x8f5d2c));
        obj.material.roughness = 0.40;
      }
    }
  });
  root.add(model);
  root.position.set(x, 0, z);
  broodGroup.add(root);

  const flyObj = {
    x, z, y: 0, yaw, sex,
    isLarva: false,
    isResident,
    label: isResident ? 'Firstborn Resident (Golden wᵃ)' : `Sibling #${childCounter}`,
    stayLimitS: isResident ? Infinity : (22 + Math.random() * 12),
    maturity: 0.48,
    speed: 0.45,
    ageS: 0,
    walkPhase: 0,
    wanderAng: yaw,
    wanderCd: 1.5 + Math.random() * 2.0,
    departing: false,
    root, joints, restQuats, tintMats, teneralColor,
    pose: makePose(),
  };
  root.traverse((obj) => { obj.userData.broodRef = flyObj; });
  offspringFlies.push(flyObj);

  if (isResident) {
    firstbornChild = flyObj;
    toast(`✨ Firstborn ${isMale ? '♂' : '♀'} Resident eclosed (golden wᵃ apricot eyes + green ring — stays forever! Click to watch its brain mature!)`);
  } else {
    toast(`🪰 ${flyObj.label} (${isMale ? '♂' : '♀'}) eclosed — will explore briefly, then fly the coop!`);
  }

  // Seamless larva/pupa -> young adult handoff if user had its pupa brain window open!
  if (inheritedRef && selectedChild === inheritedRef) {
    openChildBrain(flyObj);
  }
}

function updateBrood(dt) {
  // 1. Incubate laid eggs & hatch into L1 larvae (cap 6 active larvae/pupae)
  for (let i = eggMeshes.length - 1; i >= 0; i--) {
    const eg = eggMeshes[i];
    if (eg.userData.bornT < 1.0) {
      eg.userData.bornT = Math.min(1.0, eg.userData.bornT + dt * 1.4);
      eg.scale.setScalar(0.25 + 0.75 * smoothstep(eg.userData.bornT));
    }
    eg.userData.ageS = (eg.userData.ageS || 0) + dt;
    const hatchAt = eg.userData.hatchAt || 20;
    if (eg.userData.ageS > hatchAt - 3.0) {
      eg.rotation.z = Math.sin(animT * 26 + i * 2.1) * 0.14;
    }
    if (eg.userData.ageS >= hatchAt && larvae.length < 6) {
      const lx = eg.position.x, lz = eg.position.z;
      eggsGroup.remove(eg);
      eggMeshes.splice(i, 1);
      spawnLarva(lx, lz);
    }
  }

  // 2. Step L1 -> L2 -> L3 wandering -> Puparium -> Eclosion
  let nLarva = 0, nPupa = 0;
  const paleAmber = new THREE.Color(0xd9a13b);
  const chestnut = new THREE.Color(0x6b3a17);
  for (let i = larvae.length - 1; i >= 0; i--) {
    const lv = larvae[i];
    lv.ageS += dt;
    const t = lv.ageS;
    if (t < 16) {
      // L1: stays on ripe peach foraging
      lv.stage = 'L1';
      lv.maturity = 0.14 + 0.06 * (t / 16);
      lv.root.scale.setScalar(0.45 + (0.72 - 0.45) * (t / 16));
      nLarva++;
    } else if (t < 34) {
      // L2: larger active peach foraging
      lv.stage = 'L2';
      lv.maturity = 0.20 + 0.07 * ((t - 16) / 18);
      lv.root.scale.setScalar(0.72 + (1.05 - 0.72) * ((t - 16) / 18));
      nLarva++;
    } else if (t < 52) {
      // L3 wandering: climbs off peach toward dry pupariation spot on floor
      if (lv.stage !== 'L3') {
        lv.stage = 'L3';
        toast('🐛 L3 larva wandering off peach to pupate…');
      }
      lv.maturity = 0.27 + 0.08 * ((t - 34) / 18);
      lv.root.scale.setScalar(1.05 + (1.32 - 1.05) * ((t - 34) / 18));
      nLarva++;
    } else if (t < 76) {
      // Puparium metamorphosis (pale amber -> chestnut brown)
      if (lv.stage !== 'pupa') {
        lv.stage = 'pupa';
        lv.bodyGroup.visible = false;
        lv.pupaGroup.visible = true;
        lv.root.scale.setScalar(1.08);
        toast('🫘 Puparium formed — metamorphosis underway!');
      }
      const pFrac = Math.min(1, (t - 52) / 24);
      lv.maturity = 0.35 + 0.13 * pFrac;
      lv.pupaMat.color.copy(paleAmber).lerp(chestnut, smoothstep(pFrac));
      const dPeachP = Math.hypot(lv.x - PEACH_POS.x, lv.z - PEACH_POS.y);
      const py = dPeachP <= PEACH_R * 0.85 ? 0.21 : (dPeachP >= PEACH_R * 1.18 ? 0.05 : THREE.MathUtils.lerp(0.21, 0.05, (dPeachP - PEACH_R * 0.85) / (PEACH_R * 0.33)));
      lv.root.position.set(lv.x, py, lv.z);
      nPupa++;
      continue;
    } else {
      // Eclosion -> spawn young teneral adult fly (transfer selectedChild seamlessly!)
      const ex = lv.x, ez = lv.z, eyaw = lv.yaw;
      broodGroup.remove(lv.root);
      larvae.splice(i, 1);
      spawnOffspringFly(ex, ez, eyaw, lv);
      continue;
    }

    // Active larval peristaltic locomotion + subtle olfactory head casting
    let spd = lv.stage === 'L1' ? 0.14 : (lv.stage === 'L2' ? 0.21 : 0.30);
    if (lv.stage === 'L1' || lv.stage === 'L2') {
      lv.wanderCd -= dt;
      if (lv.wanderCd <= 0) {
        lv.wanderCd = 1.2 + Math.random() * 1.8;
        lv.wanderAng += (Math.random() - 0.5) * 1.9;
      }
      const dxP = lv.x - PEACH_POS.x, dzP = lv.z - PEACH_POS.y;
      if (Math.hypot(dxP, dzP) > PEACH_R * 0.68) {
        lv.wanderAng = Math.atan2(-dxP, -dzP) + (Math.random() - 0.5) * 0.6;
      }
    } else {
      // L3 climbs toward dry mossy pupariation spot
      const tx = lv.pupaTarget.x - lv.x, tz = lv.pupaTarget.z - lv.z;
      const td = Math.hypot(tx, tz);
      if (td > 0.18) {
        lv.wanderAng = Math.atan2(tx, tz);
      } else {
        spd = 0.04;
        lv.wanderAng += (Math.random() - 0.5) * dt * 1.4;
      }
    }
    const castAng = Math.sin(animT * 3.8 + lv.phase) * 0.20;
    lv.yaw = lerpAngle(lv.yaw, lv.wanderAng + castAng, Math.min(1, dt * 3.0));
    lv.x += Math.sin(lv.yaw) * spd * dt;
    lv.z += Math.cos(lv.yaw) * spd * dt;
    const dPeach = Math.hypot(lv.x - PEACH_POS.x, lv.z - PEACH_POS.y);
    const py = dPeach <= PEACH_R * 0.85
      ? 0.21
      : (dPeach >= PEACH_R * 1.18
        ? 0.06
        : THREE.MathUtils.lerp(0.21, 0.06, (dPeach - PEACH_R * 0.85) / (PEACH_R * 0.33)));
    lv.root.position.set(lv.x, py, lv.z);
    lv.root.rotation.y = lv.yaw;

    // Posterior-to-anterior peristaltic wave across the 7 segments
    lv.phase += dt * (lv.stage === 'L3' ? 7.5 : 5.4);
    for (let s = 0; s < lv.segments.length; s++) {
      const seg = lv.segments[s];
      const wave = Math.sin(lv.phase - (lv.segments.length - 1 - s) * 0.85);
      const bump = Math.max(0, wave);
      seg.position.z = seg.userData.baseZ + wave * 0.011;
      seg.scale.set(0.95 + bump * 0.12, 0.84 + bump * 0.14, 1.18 - bump * 0.14);
    }
  }

  // 3. Autonomous young teneral offspring flies (Firstborn stays permanently; siblings explore then fly off!)
  for (let i = offspringFlies.length - 1; i >= 0; i--) {
    const f = offspringFlies[i];
    f.ageS += dt;
    // Maturation progression (Firstborn 0.48 -> 1.00 over 90s; siblings 0.48 -> 0.72 over 30s)
    f.maturity = f.isResident
      ? Math.min(1.0, 0.48 + 0.52 * (f.ageS / 90.0))
      : Math.min(0.72, 0.48 + 0.24 * (f.ageS / 30.0));
    if (f.ageS <= 10.5) {
      const dark = smoothstep(Math.min(1, f.ageS / 10.0));
      for (let m = 0; m < f.tintMats.length; m++) {
        f.tintMats[m].mat.color.copy(f.teneralColor).lerp(f.tintMats[m].target, dark);
      }
    }
    if (!f.isResident && !f.departing && f.ageS >= f.stayLimitS) {
      f.departing = true;
      f.speed = 0.85;
      toast(`🪰 ${f.label} spread its wings and flew the coop!`);
    }
    if (f.departing) {
      f.y += dt * 3.2;
      f.x += Math.sin(f.yaw) * 1.3 * dt;
      f.z += Math.cos(f.yaw) * 1.3 * dt;
      const flap = Math.sin(animT * 52 + i) * 0.55;
      setJointRot(f, 'l_wing', 0, 0.35, 0.45 + flap);
      setJointRot(f, 'r_wing', 0, -0.35, -0.45 - flap);
      f.root.position.set(f.x, f.y, f.z);
      f.root.rotation.set(0, f.yaw - Math.PI * 0.5, 0.25);
      if (f.y > 5.5) {
        if (selectedChild === f) {
          closeChildBrain();
          toast(`🪰 ${f.label} left the terrarium — child brain window closed.`);
        }
        broodGroup.remove(f.root);
        offspringFlies.splice(i, 1);
      }
      continue;
    }
    f.wanderCd -= dt;
    if (f.wanderCd <= 0) {
      f.wanderCd = 1.6 + Math.random() * 2.4;
      f.wanderAng += (Math.random() - 0.5) * 1.8;
    }
    f.yaw = lerpAngle(f.yaw, f.wanderAng, Math.min(1, dt * 3.2));
    f.x += Math.sin(f.yaw) * f.speed * dt;
    f.z += Math.cos(f.yaw) * f.speed * dt;
    f.walkPhase = (f.walkPhase || 0) + f.speed * dt * 16.0;
    keepInsideArena(f);
    f.root.position.set(f.x, peachSurfaceY(f.x, f.z), f.z);
    f.root.rotation.order = 'YXZ';
    f.root.rotation.set(0, f.yaw - Math.PI * 0.5, 0);
    // Distance-integrated tripod leg gait (no foot skating!)
    const legNames = ['lf', 'lm', 'lh', 'rf', 'rm', 'rh'];
    const ph = [0, Math.PI, 0, Math.PI, 0, Math.PI];
    const amp = Math.abs(f.speed) > 0.01 ? Math.min(1.0, Math.abs(f.speed) / 0.50) : 0;
    legNames.forEach((lg, idx) => {
      const sw = Math.sin(f.walkPhase + ph[idx]) * 0.26 * amp;
      setJointRot(f, `${lg}_coxa`, 0, sw, 0);
      setJointRot(f, `${lg}_femur`, 0, 0, -Math.max(0, Math.cos(f.walkPhase + ph[idx])) * 0.16 * amp);
    });
    setJointRot(f, 'l_wing', 0, 0.05, 0);
    setJointRot(f, 'r_wing', 0, -0.05, 0);
  }

  const bc = $('chip-brood');
  if (bc) {
    const nYoung = offspringFlies.filter((f) => !f.departing).length;
    bc.textContent = `🥚 ${eggMeshes.length} · 🐛 ${nLarva} · 🫘 ${nPupa} · 🪰 ${nYoung}`;
  }
}

// -----------------------------------------------------------------------------
// Standalone Clickable Child Maturing Brain Window (Winding 2023 -> Adult Scale)
// -----------------------------------------------------------------------------
function initChildBrainCanvas() {
  const cv = $('child-brain-canvas');
  if (!cv || cbRenderer) return;
  cbRenderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
  cbRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  cbScene = new THREE.Scene();
  cbCamera = new THREE.PerspectiveCamera(40, 2.0, 0.1, 20);
  cbCamera.position.set(0, 0.35, 3.0);
  cbControls = new OrbitControls(cbCamera, cv);
  cbControls.enableDamping = true;
  cbControls.dampingFactor = 0.08;
  cbControls.minDistance = 1.4;
  cbControls.maxDistance = 6.5;
  cbControls.target.set(0, 0, 0);
  const w = cv.clientWidth || 298;
  const h = cv.clientHeight || 152;
  cbRenderer.setSize(w, h, false);
  cbCamera.aspect = w / h;
  cbCamera.updateProjectionMatrix();
}

async function loadLarvaConnectomeBin() {
  try {
    const resp = await fetch('./assets/larva_winding2023_v10.bin');
    if (!resp.ok) return;
    const buf = await resp.arrayBuffer();
    const dv = new DataView(buf);
    const metaLen = dv.getUint32(8, true);
    const metaText = new TextDecoder().decode(new Uint8Array(buf, 12, metaLen));
    const meta = JSON.parse(metaText);
    const pad = (4 - (metaLen % 4)) % 4;
    let off = 12 + metaLen + pad;
    off += meta.n_neurons * 4; // sub_to_full int32
    off += (meta.n_neurons + 1) * 4; // pre_indptr uint32
    off += meta.n_edges * 2; // st_post uint16
    off += meta.n_edges * 2; // st_cnt int16
    larvaRealPos = new Float32Array(buf, off, meta.n_neurons * 3).slice();
    off += meta.n_neurons * 12;
    larvaRealRole = new Uint8Array(buf, off, meta.n_neurons).slice();
    larvaMeta = meta;
    // Rebuild child cloud if already open so real Winding 2023 coords show immediately!
    if (selectedChild && cbCloud) rebuildChildBrainCloud(selectedChild.sex);
  } catch (e) {
    console.warn('Optional larva_winding2023_v10.bin skipped:', e);
  }
}

function rebuildChildBrainCloud(sex) {
  initChildBrainCanvas();
  if (!cbScene) return;
  if (cbCloud) {
    cbScene.remove(cbCloud);
    cbCloud.geometry.dispose();
    cbCloud.material.dispose();
    cbCloud = null;
  }
  const N = 640;
  const srcPts = (sex === 'male' ? mCloud : fCloud) || fCloud || mCloud;
  const srcAttr = srcPts ? srcPts.geometry.attributes.position : null;
  const larvN = larvaRealPos ? Math.floor(larvaRealPos.length / 3) : 0;
  cbCorePos = new Float32Array(N * 3);
  cbAdultPos = new Float32Array(N * 3);
  cbCurPos = new Float32Array(N * 3);
  cbBaseCol = new Float32Array(N * 3);
  cbCurCol = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    let ax, ay, az;
    if (srcAttr && srcAttr.count > 0) {
      const si = Math.floor((i / N) * srcAttr.count);
      ax = srcAttr.getX(si) * 0.96;
      ay = srcAttr.getY(si) * 0.96;
      az = srcAttr.getZ(si) * 0.96;
    } else {
      const u = ((i * 2654435761) >>> 0) / 4294967296;
      const th = u * Math.PI * 2;
      const ph = Math.acos(2 * (((i * 0.6180339) % 1)) - 1);
      const rad = 0.45 + 0.55 * (((i * 0.381966) % 1));
      ax = Math.sin(ph) * Math.cos(th) * rad * 1.15;
      ay = Math.cos(ph) * rad * 0.62;
      az = Math.sin(ph) * Math.sin(th) * rad * 0.72;
    }
    cbAdultPos[i * 3] = ax; cbAdultPos[i * 3 + 1] = ay; cbAdultPos[i * 3 + 2] = az;
    // Use REAL Winding et al. (2023) larval brain coordinates when loaded!
    if (larvN > 0) {
      const li = Math.floor((i / N) * larvN);
      cbCorePos[i * 3] = larvaRealPos[li * 3];
      cbCorePos[i * 3 + 1] = larvaRealPos[li * 3 + 1];
      cbCorePos[i * 3 + 2] = larvaRealPos[li * 3 + 2];
    } else {
      cbCorePos[i * 3] = ax * 0.34;
      cbCorePos[i * 3 + 1] = ay * 0.38;
      cbCorePos[i * 3 + 2] = az * 0.40;
    }
    cbCurPos[i * 3] = cbCorePos[i * 3];
    cbCurPos[i * 3 + 1] = cbCorePos[i * 3 + 1];
    cbCurPos[i * 3 + 2] = cbCorePos[i * 3 + 2];
    const rt = (larvaRealRole && larvN > 0) ? larvaRealRole[Math.floor((i / N) * larvN)] : 0;
    const rc = ROLE_COLORS[rt] || [0.22, 0.74, 0.55];
    cbBaseCol[i * 3] = rc[0] * 0.42; cbBaseCol[i * 3 + 1] = rc[1] * 0.42; cbBaseCol[i * 3 + 2] = rc[2] * 0.42;
    cbCurCol[i * 3] = cbBaseCol[i * 3]; cbCurCol[i * 3 + 1] = cbBaseCol[i * 3 + 1]; cbCurCol[i * 3 + 2] = cbBaseCol[i * 3 + 2];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(cbCurPos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(cbCurCol, 3));
  const mat = new THREE.PointsMaterial({
    size: 0.048, vertexColors: true, transparent: true, opacity: 0.88,
    blending: THREE.NormalBlending, depthWrite: false,
  });
  cbCloud = new THREE.Points(geo, mat);
  cbBeams = createBeamPool(cbCloud, cbCurPos);
  cbScene.add(cbCloud);
  cbSexBuilt = sex;
}

function openChildBrain(entity) {
  selectedChild = entity;
  const win = $('child-brain-win');
  if (win) win.classList.remove('hidden');
  if (!cbCloud || cbSexBuilt !== entity.sex) rebuildChildBrainCloud(entity.sex);
  if (cbRenderer && cbCamera) {
    const cv = $('child-brain-canvas');
    const w = cv.clientWidth || 298;
    const h = cv.clientHeight || 152;
    cbRenderer.setSize(w, h, false);
    cbCamera.aspect = w / h;
    cbCamera.updateProjectionMatrix();
  }
}

function closeChildBrain() {
  selectedChild = null;
  const win = $('child-brain-win');
  if (win) win.classList.add('hidden');
}

function updateChildBrain(dt) {
  if (!selectedChild || !cbRenderer || !cbCloud) return;
  const ent = selectedChild;
  const win = $('child-brain-win');
  if (!win || win.classList.contains('hidden')) return;

  const matVal = Math.max(0.12, Math.min(1.0, ent.maturity || 0.14));
  const blend = smoothstep(matVal);
  const N = cbCurPos.length / 3;
  const pupaPulse = (!ent.isLarva) ? 0 : (ent.stage === 'pupa' ? (0.04 * Math.sin(animT * 6.0)) : 0);
  for (let i = 0; i < N; i++) {
    const p = i * 3;
    cbCurPos[p] = cbCorePos[p] + (cbAdultPos[p] - cbCorePos[p]) * blend;
    cbCurPos[p + 1] = cbCorePos[p + 1] + (cbAdultPos[p + 1] - cbCorePos[p + 1]) * blend;
    cbCurPos[p + 2] = cbCorePos[p + 2] + (cbAdultPos[p + 2] - cbCorePos[p + 2]) * blend;
    cbCurCol[p] = cbCurCol[p] * 0.86 + (cbBaseCol[p] + pupaPulse) * 0.14;
    cbCurCol[p + 1] = cbCurCol[p + 1] * 0.86 + (cbBaseCol[p + 1] + pupaPulse * 0.7) * 0.14;
    cbCurCol[p + 2] = cbCurCol[p + 2] * 0.86 + cbBaseCol[p + 2] * 0.14;
  }
  cbCloud.geometry.attributes.position.needsUpdate = true;
  cbCloud.geometry.attributes.color.needsUpdate = true;
  cbCloud.rotation.x = 0.20;
  cbCloud.rotation.y = animT * 0.42;

  // Sensor-coupled live meters & calm NormalBlending synaptic firing lines
  const dPeach = Math.hypot(ent.x - PEACH_POS.x, ent.z - PEACH_POS.y);
  const dParents = Math.min(Math.hypot(ent.x - male.x, ent.z - male.z), Math.hypot(ent.x - female.x, ent.z - female.z));
  const sugHz = dPeach < PEACH_R * 1.15 ? 92 : (world.sugarBoost > 0 ? 36 : 4);
  const optHz = ent.isLarva ? (ent.stage === 'pupa' ? 4 : 14) : Math.round((1.0 - Math.min(1, dParents / 7.5)) * 120 * blend);
  const mbHz = ent.stage === 'pupa' ? 28 : Math.round((sugHz * 0.45 + 18) * (0.45 + 0.55 * blend));
  const gfHz = world.predActive ? Math.round(140 * (ent.isLarva ? 0.3 : blend)) : 0;

  cbFlashTimer += dt;
  if (cbFlashTimer > 0.08 && cbBeams) {
    cbFlashTimer = 0;
    const activeN = Math.max(80, Math.floor(N * (0.28 + 0.72 * blend)));
    const bursts = gfHz > 40 ? 10 : (sugHz > 40 ? 6 : 3);
    for (let k = 0; k < bursts; k++) {
      const a = Math.floor(Math.random() * activeN);
      const b = Math.floor(Math.random() * activeN);
      const col = gfHz > 40 ? [0.98, 0.44, 0.52] : (sugHz > 40 ? [0.98, 0.80, 0.24] : [0.32, 0.86, 0.66]);
      cbCurCol[a * 3] = col[0]; cbCurCol[a * 3 + 1] = col[1]; cbCurCol[a * 3 + 2] = col[2];
      // Push line beam into pool (matches createBeamPool: { lines, pos, col, baseCol, life, ptr })
      const idx = cbBeams.ptr;
      cbBeams.ptr = (cbBeams.ptr + 1) % MAX_BEAMS;
      const o = idx * 6;
      cbBeams.pos[o] = cbCurPos[a * 3]; cbBeams.pos[o + 1] = cbCurPos[a * 3 + 1]; cbBeams.pos[o + 2] = cbCurPos[a * 3 + 2];
      cbBeams.pos[o + 3] = cbCurPos[b * 3]; cbBeams.pos[o + 4] = cbCurPos[b * 3 + 1]; cbBeams.pos[o + 5] = cbCurPos[b * 3 + 2];
      cbBeams.baseCol[idx * 3] = col[0]; cbBeams.baseCol[idx * 3 + 1] = col[1]; cbBeams.baseCol[idx * 3 + 2] = col[2];
      cbBeams.life[idx] = 0.85;
    }
    cbBeams.lines.geometry.attributes.position.needsUpdate = true;
  }
  decayBrainBeams(cbBeams, dt);
  if (cbControls) cbControls.update();
  cbRenderer.render(cbScene, cbCamera);

  // Update header, stage, maturation scale readout & 4 meters
  const estNeurons = Math.round(2956 + (138000 - 2956) * Math.pow(blend, 1.35));
  const estKcPn = (0.70 + (7.61 - 0.70) * blend).toFixed(2);
  let stageTxt = 'L1 Larva';
  if (ent.isLarva) {
    stageTxt = ent.stage === 'pupa' ? 'Puparium (Pruning & Remodeling)' : `${ent.stage} Larva`;
  } else if (matVal < 0.62) stageTxt = ent.isResident ? 'Golden wᵃ • Teneral' : 'Teneral Adult';
  else if (matVal < 0.88) stageTxt = ent.isResident ? 'Golden wᵃ • Maturing Lobes' : 'Young Adult';
  else stageTxt = ent.isResident ? 'Golden wᵃ • Mature Resident' : 'Adult Sibling';

  $('cb-title').textContent = ent.isResident ? '✨ Firstborn Resident Brain' : (ent.isLarva ? '🐛 Developing Larval Brain' : `🪰 ${ent.label} Brain`);
  $('cb-stage').textContent = `${ent.sex === 'male' ? '♂' : '♀'} ${stageTxt}`;
  $('cb-scale-tag').textContent = `~${estNeurons >= 10000 ? Math.round(estNeurons / 1000) + 'K' : estNeurons.toLocaleString()}n • KC/PN ${estKcPn}`;
  $('cb-mat-pct').textContent = `${Math.round(matVal * 100)}%`;
  $('cb-mat-fill').style.width = `${Math.round(matVal * 100)}%`;
  $('cb-m-opt').style.width = `${Math.min(100, optHz / 1.5)}%`; $('cb-v-opt').textContent = optHz;
  $('cb-m-mb').style.width = `${Math.min(100, mbHz)}%`; $('cb-v-mb').textContent = mbHz;
  $('cb-m-sug').style.width = `${Math.min(100, sugHz)}%`; $('cb-v-sug').textContent = sugHz;
  $('cb-m-gf').style.width = `${Math.min(100, gfHz / 1.5)}%`; $('cb-v-gf').textContent = gfHz;
}

function nudgeEncounter() {
  if (male.mode === 'mount') return;
  male.refractTimer = 0;
  male.arousal = 0.85;
  const backAng = female.yaw + Math.PI;
  male.x = THREE.MathUtils.clamp(female.x + Math.sin(backAng) * 2.1, -ARENA_R + 0.8, ARENA_R - 0.8);
  male.z = THREE.MathUtils.clamp(female.z + Math.cos(backAng) * 2.1, -ARENA_R + 0.8, ARENA_R - 0.8);
  male.yaw = Math.atan2(female.x - male.x, female.z - male.z);
  male.mode = 'chase';
  toast(female.mated
    ? '✨ Encounter (Mated ♀): watch male taste/smell her cVA & female reject via DNp13!'
    : '✨ Encounter (Virgin ♀): watch LC10a chase → tap → 90° wing song → dorsal mount!');
}

function peachSurfaceY(x, z) {
  let y = 0.0;
  const check = (px, pz, r) => {
    const d = Math.hypot(x - px, z - pz);
    if (d <= r * 0.85) return 0.15;
    if (d >= r * 1.18) return 0.0;
    return THREE.MathUtils.lerp(0.15, 0.0, (d - r * 0.85) / (r * 0.33));
  };
  y = Math.max(y, check(PEACH_POS.x, PEACH_POS.y, PEACH_R));
  for (const p of extraPeaches) y = Math.max(y, check(p.x, p.z, p.r));
  return y;
}

function pushApart(a, b, minDist, lockB = false) {
  const dx = a.x - b.x;
  const dz = a.z - b.z;
  const d = Math.hypot(dx, dz);
  if (d >= minDist) return;
  const nx = d > 1e-4 ? dx / d : 1.0;
  const nz = d > 1e-4 ? dz / d : 0.0;
  const ov = minDist - d;
  if (lockB) {
    a.x += nx * ov;
    a.z += nz * ov;
  } else {
    a.x += nx * ov * 0.5;
    a.z += nz * ov * 0.5;
    b.x -= nx * ov * 0.5;
    b.z -= nz * ov * 0.5;
  }
}

function separateFlies() {
  // Exact GLB bounds: female len ~1.70, male len ~1.42 -> 1.75 gives clean air gap even head-to-head!
  if (male.mode !== 'vault' && male.mode !== 'mount' && male.mode !== 'dismount') {
    const fLocked = female.mode === 'accept' || female.mode === 'lay_egg' || female.mode === 'feed';
    pushApart(male, female, 1.75, fLocked);
  }
  // Prevent eclosed offspring flies from clipping through adults or each other
  const active = offspringFlies.filter((f) => !f.departing);
  for (let i = 0; i < active.length; i++) {
    const off = active[i];
    pushApart(off, male, 1.45, true);
    pushApart(off, female, 1.45, true);
    for (let j = i + 1; j < active.length; j++) {
      pushApart(off, active[j], 1.35, false);
    }
    keepInsideArena(off);
  }
}

function keepInsideArena(fly) {
  const r = Math.hypot(fly.x, fly.z);
  if (r > ARENA_R - 0.45) {
    const inward = Math.atan2(-fly.x, -fly.z);
    fly.x = (fly.x / r) * (ARENA_R - 0.45);
    fly.z = (fly.z / r) * (ARENA_R - 0.45);
    fly.wanderAng = inward + (Math.random() - 0.5) * 0.9;
    fly.yaw = lerpAngle(fly.yaw, fly.wanderAng, 0.2);
  }
}

function stepWorld(dt, nowMs) {
  // Auto-Life random ambient moments
  if (world.darkAutoTimer > 0) {
    world.darkAutoTimer -= dt;
    if (world.darkAutoTimer <= 0 && world.darkMode) {
      setDarkMode(false, '☀️ Morning light returns — EPG compass snaps back to Sun Lock!');
    }
  }
  if (world.autoLife) {
    world.autoCd -= dt;
    if (world.autoCd <= 0) {
      world.autoCd = 14 + Math.random() * 12;
      const roll = Math.random();
      if (roll < 0.28) triggerPredator();
      else if (roll < 0.52) triggerDust();
      else if (roll < 0.72) { world.sugarBoost = 6.0; toast('🍑 Warm peach aroma wafting through terrarium…'); }
      else if (roll < 0.86 && !world.darkMode) {
        world.darkAutoTimer = 14.0;
        setDarkMode(true, '🌑 Brief nightfall — watch EPG compass hold & drift to 4 NMDA basins!');
      } else if (male.mode !== 'mount' && female.mated) spawnEgg();
    }
  }
  // Smoothly interpolate terrarium lighting between golden daylight & moonlit darkness
  const targetDark = world.darkMode ? 1.0 : 0.0;
  world.darkBlend += (targetDark - world.darkBlend) * Math.min(1, dt * 2.4);
  if (hemiLight && sunLight && fillLight && rimLight) {
    const db = world.darkBlend;
    hemiLight.intensity = THREE.MathUtils.lerp(0.78, 0.24, db);
    sunLight.intensity = THREE.MathUtils.lerp(2.15, 0.14, db);
    fillLight.intensity = THREE.MathUtils.lerp(0.45, 0.28, db);
    rimLight.intensity = THREE.MathUtils.lerp(0.55, 1.05, db);
    rimLight.color.setHex(db > 0.5 ? 0x67e8f9 : 0xffd79a);
    if (scene.fog) scene.fog.color.copy(dayFogCol).lerp(nightFogCol, db);
    scene.background = db > 0.55 ? nightSkyCol : daySkyBg;
    scene.environmentIntensity = THREE.MathUtils.lerp(0.24, 0.10, db);
  }
  if (sunbeamMats.length) {
    sunbeamMats.forEach((b) => { b.mat.opacity = b.baseOp * Math.max(0, 1 - world.darkBlend * 1.15); });
  }
  gymAudio.updateAmbience(dt, world.darkMode, world.rainMode);
  world.sugarBoost = Math.max(0, world.sugarBoost - dt);
  world.bitterPulse = Math.max(0, world.bitterPulse - dt);
  world.encounterCd = Math.max(0, world.encounterCd - dt);
  world.dustSensTimer = Math.max(0, world.dustSensTimer - dt);
  if (dropToolTimer > 0) {
    dropToolTimer -= dt;
    if (dropToolTimer <= 0 && world.dropTool) {
      world.dropTool = null;
      updateDropButtons();
    }
  }
  if (rainLines) {
    rainLines.visible = world.rainMode;
    if (world.rainMode) {
      const rp = rainLines.geometry.attributes.position.array;
      for (let i = 0; i < rainVel.length; i++) {
        let y = rp[i * 6 + 1] - rainVel[i] * dt;
        if (y < 0.05) {
          const a = Math.random() * Math.PI * 2;
          const rr = Math.sqrt(Math.random()) * ARENA_R;
          rp[i * 6] = Math.cos(a) * rr;
          rp[i * 6 + 2] = Math.sin(a) * rr;
          rp[i * 6 + 3] = rp[i * 6] - 0.04;
          rp[i * 6 + 5] = rp[i * 6 + 2];
          y = 7.2 + Math.random() * 1.2;
        }
        rp[i * 6 + 1] = y;
        rp[i * 6 + 4] = y - 0.36;
      }
      rainLines.geometry.attributes.position.needsUpdate = true;
    }
  }
  rainRipples.forEach((rp) => {
    rp.mesh.visible = world.rainMode;
    if (!world.rainMode) return;
    rp.t += dt;
    if (rp.t >= rp.dur) {
      rp.t = 0;
      const a = Math.random() * Math.PI * 2;
      const rr = Math.sqrt(Math.random()) * (ARENA_R - 0.6);
      rp.mesh.position.set(Math.cos(a) * rr, 0.028, Math.sin(a) * rr);
    }
    const u = rp.t / rp.dur;
    rp.mesh.scale.setScalar(0.35 + u * 1.85);
    rp.mesh.material.opacity = (1 - u) * 0.45;
  });
  male.refractTimer = Math.max(0, male.refractTimer - dt);
  if (male.refractTimer <= 0 && male.mode !== 'mount') {
    male.arousal = Math.min(0.82, male.arousal + dt * 0.035);
  }

  // Mated female Sex Peptide timer (compressed 7-day refractory period)
  if (female.mated) {
    female.matedTimer -= dt;
    female.cvaCoat = Math.max(0.25, female.matedTimer / MATED_WINDOW_S);
    if (female.matedTimer <= 0) {
      female.mated = false;
      female.cvaCoat = 0;
      female.receptivity = 0;
      updateMatedBtn();
      toast('♀ Female returned to receptive state (SAG → pC1a tonic ON).');
    }
  } else {
    female.cvaCoat = Math.max(0, female.cvaCoat - dt * 0.1);
  }

  // Realistic looming predator shadow physics (rapid close-range expansion for hand/dragonfly/spider)
  let loomHz = 0;
  if (world.predActive) {
    const spd = world.predKind === 'spider' ? 0.54 : (world.predKind === 'hand' ? 0.34 : 0.42);
    world.predT += dt * spd;
    const p = THREE.MathUtils.clamp(world.predT, 0, 1);
    const sx = THREE.MathUtils.lerp(world.predStart.x, world.predEnd.x, p);
    const sz = THREE.MathUtils.lerp(world.predStart.y, world.predEnd.y, p);
    predatorShadow.position.set(sx, 0.042, sz);
    const loomEnv = Math.sin(p * Math.PI);
    const sc = world.predKind === 'hand'
      ? (0.52 + 1.05 * loomEnv)
      : (world.predKind === 'dragonfly' ? (0.72 + 0.38 * loomEnv) : (0.62 + 0.45 * loomEnv));
    predatorShadow.scale.setScalar(sc);
    predatorShadow.rotation.z = world.predKind === 'hand' ? 0.25 : world.predHeading;
    predatorShadow.material.opacity = loomEnv * (world.predKind === 'hand' ? 0.62 : 0.56);
    const dPredM = Math.hypot(male.x - sx, male.z - sz);
    const dPredF = Math.hypot(female.x - sx, female.z - sz);
    if (Math.min(dPredM, dPredF) < 3.9) loomHz = 178;
    if (world.predT >= 1.0) {
      world.predActive = false;
      predatorShadow.material.opacity = 0;
    }
  }

  // Dust puff visual
  if (world.dustActive) {
    world.dustT += dt;
    const alpha = Math.max(0, 1.0 - world.dustT / 2.2) * 0.65;
    dustGroup.position.set((male.x + female.x) * 0.5, 0.2 + world.dustT * 0.25, (male.z + female.z) * 0.5);
    dustGroup.children.forEach((c) => {
      c.position.copy(c.userData.off).multiplyScalar(1 + world.dustT * 0.9);
      c.material.opacity = alpha;
    });
    if (world.dustT >= 2.2) world.dustActive = false;
  }

  // Distance & spatial geometry (real physical mm!)
  const dx = female.x - male.x;
  const dz = female.z - male.z;
  const distU = Math.hypot(dx, dz);
  const distMm = distU * UNIT_TO_MM;
  const angMtoF = Math.atan2(dx, dz);
  const relAngM = Math.abs(wrapAngle(angMtoF - male.yaw));

  // Food/bitter proximity across main + click-dropped patches + spatial MB memory stamps
  const mP = nearestAnyPatch(PEACH_POS, PEACH_R, 'p0', extraPeaches, male.x, male.z);
  const fP = nearestAnyPatch(PEACH_POS, PEACH_R, 'p0', extraPeaches, female.x, female.z);
  const mM = nearestAnyPatch(BITTER_POS, BITTER_R, 'm0', extraMolds, male.x, male.z);
  const fM = nearestAnyPatch(BITTER_POS, BITTER_R, 'm0', extraMolds, female.x, female.z);
  const mPeach = mP.d < mP.r;
  const fPeach = fP.d < fP.r;
  const mBitter = mM.d < mM.r;
  const fBitter = fM.d < fM.r;

  if (mPeach) { male.mem.set(mP.id, 1.0); if (mP.extra) mP.extra.mem = Math.min(1, mP.extra.mem + dt * 0.45); else mainPeachMem = Math.min(1, mainPeachMem + dt * 0.45); }
  if (fPeach) { female.mem.set(fP.id, 1.0); if (fP.extra) fP.extra.mem = Math.min(1, fP.extra.mem + dt * 0.45); else mainPeachMem = Math.min(1, mainPeachMem + dt * 0.45); }
  if (mBitter) { male.mem.set(mM.id, -1.0); if (mM.extra) mM.extra.mem = Math.min(1, mM.extra.mem + dt * 0.55); else mainMoldMem = Math.min(1, mainMoldMem + dt * 0.55); }
  if (fBitter) { female.mem.set(fM.id, -1.0); if (fM.extra) fM.extra.mem = Math.min(1, fM.extra.mem + dt * 0.55); else mainMoldMem = Math.min(1, mainMoldMem + dt * 0.55); }

  if (peachMemAura) peachMemAura.material.opacity = Math.min(0.65, mainPeachMem * 0.62);
  if (moldMemAura) moldMemAura.material.opacity = Math.min(0.65, mainMoldMem * 0.62);
  for (const p of extraPeaches) p.aura.material.opacity = Math.min(0.65, p.mem * 0.62);
  for (const m of extraMolds) m.aura.material.opacity = Math.min(0.65, m.mem * 0.62);

  // --- SMOOTH NEUROMUSCULAR INTEGRATORS FROM REAL LIVE EM SPIKES ---
  if (brainsReady) {
    mCmd.flee = integ(mCmd.flee, (mRates.GF || 0) > 80.0, dt, 0.14);
    fCmd.flee = integ(fCmd.flee, (fRates.GF || 0) > 75.0, dt, 0.14); // 8x above JO-B's 22.5 Hz leak!
    mCmd.groom = integ(mCmd.groom, (mRates.aDN || 0) > 25.0, dt, 0.28);
    fCmd.groom = integ(fCmd.groom, (fRates.aDN || 0) > 8.0, dt, 0.28);
    mCmd.chase = integ(mCmd.chase, (mRates.P1_strict || 0) > 2.5 && (mRates.DNa02 || 0) > 45.0, dt, 0.30);
    mCmd.song = integ(mCmd.song, (mRates.dPR1 || 0) > 60.0 || (mRates.vPR6 || 0) > 5.0, dt, 0.28);
    fCmd.accept = integ(fCmd.accept, (fRates.vpoDN || 0) > 22.0 && (fRates.JO_B || 0) > 45.0, dt, 0.30);

    mCmd.fleeOn = schmitt(mCmd.flee, mCmd.fleeOn, 0.45, 0.15);
    fCmd.fleeOn = schmitt(fCmd.flee, fCmd.fleeOn, 0.45, 0.15);
    mCmd.groomOn = schmitt(mCmd.groom, mCmd.groomOn, 0.40, 0.14);
    fCmd.groomOn = schmitt(fCmd.groom, fCmd.groomOn, 0.40, 0.14);
    mCmd.chaseOn = schmitt(mCmd.chase, mCmd.chaseOn, 0.40, 0.15);
    mCmd.songOn = schmitt(mCmd.song, mCmd.songOn, 0.40, 0.15);
  }

  // --- HANDLE ACTIVE DORSAL COPULATION (Crickmore 2-Phase Lock!) ---
  if (male.mode === 'mount') {
    world.copTimer += dt;
    const bioMin = (world.copTimer / COP_TOTAL_S) * 20.0;
    const banner = $('cop-banner');
    banner.classList.remove('hidden');
    $('cop-bar-fill').style.width = `${Math.min(100, (world.copTimer / COP_TOTAL_S) * 100)}%`;

    if (world.copTimer >= COP_PHASE_A_S && !world.copTransferDone) {
      world.copTransferDone = true;
      female.mated = true;
      female.matedTimer = MATED_WINDOW_S;
      female.cvaCoat = 1.0;
      female.receptivity = 0;
      updateMatedBtn();
      toast('🧬 Minute ~6 bio: Crz transferred Sperm + Sex Peptide + cVA!');
    }

    if (world.copTimer < COP_PHASE_A_S) {
      $('cop-phase-lbl').textContent = `PHASE A — Locked Persistence (${bioMin.toFixed(1)} / 20 min bio)`;
      $('cop-sub-lbl').textContent = 'No sperm transferred yet — male refuses to abort under predator shadow!';
    } else {
      $('cop-phase-lbl').textContent = `PHASE B — Sperm + SP + cVA Transferred (${bioMin.toFixed(1)} / 20 min bio)`;
      $('cop-sub-lbl').textContent = 'Post-transfer! Real GF spikes will now break coupling immediately.';
    }

    // Threat override test: ONLY breaks off in Phase B when REAL GF spikes cross threshold!
    const breakForThreat = world.copTransferDone && (mCmd.fleeOn || fCmd.fleeOn);
    if (breakForThreat) {
      male.mode = 'flee';
      female.mode = 'flee';
      male.fleeTimer = 2.2;
      female.fleeTimer = 2.2;
      male.mountBlend = 0;
      male.refractTimer = MALE_REFRACT_S;
      male.arousal = 0.12;
      male.x = female.x - Math.sin(female.yaw) * 1.95;
      male.z = female.z - Math.cos(female.yaw) * 1.95;
      banner.classList.add('hidden');
      toast('🦅 Phase B abort! Real GF spikes broke coupling & triggered escape.');
    } else if (world.copTimer >= COP_TOTAL_S) {
      // Smoothly slide off female's back instead of snapping!
      male.mode = 'dismount';
      male.dismountT = 0;
      male.refractTimer = MALE_REFRACT_S;
      male.arousal = 0.12;
      banner.classList.add('hidden');
      toast('✨ Copulation complete — male dismounting smoothly before aDN grooming!');
    } else {
      // Exact GLB dorsal offset (1.05): male head clears female mid-abdomen, zero clipping!
      female.mode = 'mounted';
      female.speed = 0.0;
      male.speed = 0.0;
      male.mountBlend = 1.0;
      male.x = female.x - Math.sin(female.yaw) * 1.05;
      male.z = female.z - Math.cos(female.yaw) * 1.05;
      male.yaw = female.yaw;
    }
  } else if (male.mode === 'approach_mount') {
    $('cop-banner').classList.add('hidden');
    if (mCmd.fleeOn || fCmd.fleeOn) {
      male.mode = 'flee'; male.fleeTimer = 1.8;
      female.mode = 'flee'; female.fleeTimer = 1.8;
    } else if ((fRates.vpoDN || 0) < 10.0) {
      male.mode = 'wander'; female.mode = 'wander';
    } else {
      male.approachTimer += dt;
      female.mode = 'accept';
      female.speed = 0.0;
      const sx = female.x - Math.sin(female.yaw) * 1.85;
      const sz = female.z - Math.cos(female.yaw) * 1.85;
      const dStage = Math.hypot(sx - male.x, sz - male.z);
      const angToStage = Math.atan2(sx - male.x, sz - male.z);
      if (dStage > 0.22) {
        male.yaw = lerpAngle(male.yaw, angToStage, dt * 6.5);
        male.speed = Math.min(1.35, Math.max(0.45, dStage * 1.6));
        male.x += Math.sin(male.yaw) * male.speed * dt;
        male.z += Math.cos(male.yaw) * male.speed * dt;
      } else {
        male.speed = 0.0; // pivot cleanly in place to align yaw before vaulting
        male.yaw = lerpAngle(male.yaw, female.yaw, dt * 7.5);
      }
      const angErr = Math.abs(wrapAngle(female.yaw - male.yaw));
      if ((dStage <= 0.28 && angErr <= 0.34) || male.approachTimer >= 2.6) {
        male.mode = 'vault';
        male.vaultT = 0;
        male.vaultStart = { x: male.x, z: male.z, yaw: male.yaw };
        male.mountBlend = 0;
        toast('♂ Aligned behind ♀ — smooth dorsal vault onto abdomen!');
      }
    }
  } else if (male.mode === 'vault') {
    $('cop-banner').classList.add('hidden');
    male.vaultT = Math.min(1.0, male.vaultT + dt / 0.85);
    const s = smoothstep(male.vaultT);
    const tx = female.x - Math.sin(female.yaw) * 1.05;
    const tz = female.z - Math.cos(female.yaw) * 1.05;
    male.x = THREE.MathUtils.lerp(male.vaultStart.x, tx, s);
    male.z = THREE.MathUtils.lerp(male.vaultStart.z, tz, s);
    male.yaw = lerpAngle(male.vaultStart.yaw, female.yaw, s);
    male.speed = 0.0;
    male.mountBlend = s;
    female.mode = 'mounted';
    female.speed = 0.0;
    if (male.vaultT >= 1.0) {
      male.mode = 'mount';
      world.copTimer = 0;
      world.copTransferDone = false;
      toast('❤️ Mounted — Phase A locked persistence (0–6 min bio)!');
    }
  } else if (male.mode === 'dismount') {
    $('cop-banner').classList.add('hidden');
    male.dismountT = Math.min(1.0, male.dismountT + dt / 0.75);
    const s = smoothstep(male.dismountT);
    const sx = female.x - Math.sin(female.yaw) * 1.05;
    const sz = female.z - Math.cos(female.yaw) * 1.05;
    const ex = female.x - Math.sin(female.yaw) * 1.95;
    const ez = female.z - Math.cos(female.yaw) * 1.95;
    male.x = THREE.MathUtils.lerp(sx, ex, s);
    male.z = THREE.MathUtils.lerp(sz, ez, s);
    male.yaw = female.yaw;
    male.mountBlend = 1.0 - s;
    male.speed = -0.35;
    female.mode = 'wander';
    female.speed = 0.0;
    if (male.dismountT >= 1.0) {
      male.mountBlend = 0;
      male.mode = 'wander';
      world.dustSensTimer = 4.0;
      toast('✨ Dismounted cleanly — residual wax triggers real aDN grooming!');
    }
  } else {
    $('cop-banner').classList.add('hidden');
    male.mountBlend = Math.max(0, male.mountBlend - dt * 4.0);

    // --- NON-MOUNT BEHAVIOR UPDATES (CLOSED-LOOP EM DECISIONS!) ---
    // Escape triggered STRICTLY by real returning GF spikes (minimum 1.8s smooth hold!)
    if (mCmd.fleeOn && male.fleeTimer <= 0) {
      male.fleeTimer = 1.8;
      male.wanderAng = Math.atan2(male.x - predatorShadow.position.x, male.z - predatorShadow.position.z);
      gymAudio.playWingBuzz(1.0);
    }
    if (fCmd.fleeOn && female.fleeTimer <= 0) {
      female.fleeTimer = 1.8;
      female.wanderAng = Math.atan2(female.x - predatorShadow.position.x, female.z - predatorShadow.position.z);
      gymAudio.playWingBuzz(0.88);
    }
    // Grooming triggered STRICTLY by real returning aDN spikes (minimum 2.0s smooth hold!)
    if (mCmd.groomOn && male.groomTimer <= 0 && male.fleeTimer <= 0) male.groomTimer = 2.0;
    if (fCmd.groomOn && female.groomTimer <= 0 && female.fleeTimer <= 0) female.groomTimer = 2.0;

    // Update smooth bout hold timers
    male.fleeTimer = Math.max(0, male.fleeTimer - dt);
    female.fleeTimer = Math.max(0, female.fleeTimer - dt);
    male.groomTimer = Math.max(0, male.groomTimer - dt);
    female.groomTimer = Math.max(0, female.groomTimer - dt);
    male.recoilTimer = Math.max(0, male.recoilTimer - dt);
    female.recoilTimer = Math.max(0, female.recoilTimer - dt);
    female.rejectCd = Math.max(0, female.rejectCd - dt);
    female.fendTimer = Math.max(0, female.fendTimer - dt);
    female.fendCd = Math.max(0, female.fendCd - dt);

    // Non-mating female territorial fencing (pC1d/e -> aIPg) when crowded on peach or mated!
    if ((female.mated || fPeach) && distU < 2.15 && female.fendCd <= 0 && female.fleeTimer <= 0 && female.groomTimer <= 0 && male.mode !== 'mount' && male.mode !== 'vault' && male.mode !== 'sing') {
      female.fendTimer = 1.15;
      female.fendCd = 11.0;
      female.yaw = Math.atan2(male.x - female.x, male.z - female.z);
      male.recoilTimer = 1.25;
      male.wanderAng = Math.atan2(male.x - female.x, male.z - female.z) + 0.55;
      gymAudio.playFoley('fend');
      toast('♀ Territorial wing-flick & lunge (pC1d/e → aIPg)! Male backs off.');
    }

    // Bitter recoil (SEZ multi-hop gap noted honestly — 2-hop browser prune loses MN9/MDN bitter)
    if (mBitter && male.recoilTimer <= 0) { male.recoilTimer = 1.6; male.wanderAng = male.yaw + Math.PI; toast('🧪 Male tasted bitter mold — backing up (body reflex)!'); }
    if (fBitter && female.recoilTimer <= 0) { female.recoilTimer = 1.6; female.wanderAng = female.yaw + Math.PI; toast('🧪 Female tasted bitter mold — backing up (body reflex)!'); }

    // Male state decision (gated by real EM P1/DNa02/dPR1/vPR6/DA1_lPN!)
    const canCourt = male.refractTimer <= 0 && male.arousal > 0.35 && male.fleeTimer <= 0 && male.groomTimer <= 0 && male.recoilTimer <= 0;
    const cvaHigh = (mRates.DA1_lPN || 0) > 55.0;
    const cvaDamp = cvaHigh ? 0.25 : 1.0;

    if (male.fleeTimer > 0) {
      male.mode = 'flee';
      male.speed = 3.2;
      male.yaw = lerpAngle(male.yaw, male.wanderAng, dt * 8);
    } else if (male.recoilTimer > 0) {
      male.mode = 'recoil';
      male.speed = -0.9;
    } else if (male.groomTimer > 0) {
      male.mode = 'groom';
      male.speed = 0.0;
    } else if (canCourt && distMm < 20.0 && world.encounterCd <= 0 && (mCmd.chaseOn || mCmd.songOn || distMm < 4.6)) {
      if (distMm < 4.6 && (fRates.vpoDN || 0) < 10.0 && ((fRates.JO_B || 0) > 45.0 || cvaHigh) && female.rejectCd <= 0) {
        // Real mated-state EM flip: FlyWire v783 vpoDN dropped to 0 Hz while JO-B/cVA fired!
        female.rejectCd = 9.0;
        female.mode = 'reject';
        female.recoilTimer = 1.5;
        female.wanderAng = Math.atan2(female.x - male.x, female.z - male.z);
        male.recoilTimer = 1.8;
        male.wanderAng = male.yaw + Math.PI * 0.85;
        world.encounterCd = 10.0;
        toast('♀ Non-mating rejection: v783 vpoDN=0 Hz + DA1 cVA brake!');
      } else if (distMm < 4.6 && mCmd.songOn) {
        male.mode = 'sing';
        male.speed = distMm > 3.9 ? 0.72 : 0.0; // halt outside 1.75u (3.5mm) collision shell and pivot cleanly!
        male.yaw = lerpAngle(male.yaw, angMtoF, dt * 7);
        male.singSide = wrapAngle(angMtoF - male.yaw) >= 0 ? 1 : -1;
        gymAudio.playCourtshipSong(nowMs);
        // Female receptivity ONLY climbs when REAL FlyWire v783 vpoDN > 22 Hz AND JO_B > 45 Hz!
        if ((fRates.vpoDN || 0) > 22.0 && (fRates.JO_B || 0) > 45.0) {
          const songRate = 1.0 / Math.pow(Math.max(1.2, distMm) / 3.0, 1.2);
          female.receptivity = Math.min(1.2, female.receptivity + dt * 0.18 * songRate);
          if (female.receptivity > 0.55) female.mode = 'accept';
          if (female.receptivity >= 0.85 && distMm < 5.0) {
            male.mode = 'approach_mount';
            male.approachTimer = 0;
            female.mode = 'accept';
            female.speed = 0.0;
            toast('❤️ Real v783 vpoDN accepted — male aligning smoothly behind ♀!');
          }
        }
      } else if (distMm < 18.0 && (mCmd.chaseOn || relAngM < 1.2)) {
        male.mode = 'chase';
        male.speed = (mPeach ? 0.85 : 1.70) * cvaDamp + 0.30;
        male.yaw = lerpAngle(male.yaw, angMtoF, dt * 5.0);
      }
    } else if (mPeach) {
      male.mode = 'feed';
      male.speed = 0.0; // planted firmly while sipping nectar (zero forward floating!)
    } else if (male.hopTimer > 0) {
      male.mode = 'hop';
      male.hopTimer = Math.max(0, male.hopTimer - dt);
      const u = 1.0 - male.hopTimer / male.hopDur;
      male.x = THREE.MathUtils.lerp(male.hopStart.x, male.hopEnd.x, smoothstep(u));
      male.z = THREE.MathUtils.lerp(male.hopStart.z, male.hopEnd.z, smoothstep(u));
      male.speed = 0.0;
    } else {
      male.mode = 'wander';
      male.wanderCd -= dt;
      if (male.wanderCd <= 0) {
        male.wanderCd = 2.0 + Math.random() * 2.5;
        if (male.mem.get(mM.id) < 0 && mM.d < 2.6) {
          male.wanderAng = Math.atan2(male.x - mM.x, male.z - mM.z);
        } else if ((male.refractTimer > 0 || male.mem.get(mP.id) > 0) && Math.random() < 0.6) {
          male.wanderAng = Math.atan2(mP.x - male.x, mP.z - male.z) + (Math.random() - 0.5) * 0.7;
        } else {
          male.wanderAng += (Math.random() - 0.5) * 1.6;
        }
      }
      male.yaw = lerpAngle(male.yaw, male.wanderAng, dt * 2.2);
      male.speed = 0.85;
      if (!world.darkMode && Math.random() < dt * 0.06) maybeStartHop(male);
    }

    // Female state decision (escape/groom/accept gated by real EM!)
    if (female.fleeTimer > 0) {
      female.mode = 'flee';
      female.speed = 3.2;
      female.yaw = lerpAngle(female.yaw, female.wanderAng, dt * 8);
    } else if (female.fendTimer > 0) {
      female.mode = 'fend';
      female.speed = female.fendTimer > 0.75 ? 1.15 : 0.0;
    } else if (female.recoilTimer > 0) {
      female.mode = female.rejectCd > 7.5 ? 'reject' : 'recoil';
      female.speed = female.rejectCd > 7.5 ? 1.8 : -0.8;
      if (female.rejectCd > 7.5) female.yaw = lerpAngle(female.yaw, female.wanderAng, dt * 6);
    } else if (female.groomTimer > 0) {
      female.mode = 'groom';
      female.speed = 0.0;
    } else if (fCmd.accept > 0.35 && male.mode === 'sing') {
      female.layActive = false; female.layPhase = 'none';
      female.mode = 'accept';
      female.speed = 0.0; // receptive female halts cleanly as in real Drosophila!
    } else if (female.layActive) {
      // Realistic 3-phase Drosophila oviposition on the ripe peach!
      female.layT += dt;
      female.mode = 'lay_egg';
      if (female.layT < 1.15) {
        female.layPhase = 'probe';
        female.speed = 0.0;
      } else if (female.layT < 3.25) {
        female.layPhase = 'deposit';
        female.speed = 0.0;
        if (female.layT >= 2.85 && !female.eggDeposited) {
          female.eggDeposited = true;
          spawnEgg();
        }
      } else if (female.layT < 4.35) {
        female.layPhase = 'lift';
        female.speed = 0.48; // step slowly forward to reveal the freshly laid egg!
      } else {
        female.layActive = false;
        female.layPhase = 'none';
        female.eggCd = 14 + Math.random() * 8;
      }
    } else if (fPeach) {
      female.mode = female.mated ? 'lay_egg' : 'feed';
      female.speed = 0.0; // planted firmly on peach while feeding/awaiting oviposition!
      if (female.mated) {
        female.eggCd -= dt;
        if (female.eggCd <= 0) {
          female.layActive = true;
          female.layT = 0;
          female.layPhase = 'probe';
          female.eggDeposited = false;
          toast('♀ Mated female probing peach flesh to lay an egg (oviDN)…');
        }
      }
    } else if (female.hopTimer > 0) {
      female.mode = 'hop';
      female.hopTimer = Math.max(0, female.hopTimer - dt);
      const u = 1.0 - female.hopTimer / female.hopDur;
      female.x = THREE.MathUtils.lerp(female.hopStart.x, female.hopEnd.x, smoothstep(u));
      female.z = THREE.MathUtils.lerp(female.hopStart.z, female.hopEnd.z, smoothstep(u));
      female.speed = 0.0;
    } else {
      female.mode = 'wander';
      female.receptivity = Math.max(0, female.receptivity - dt * 0.05);
      female.wanderCd -= dt;
      if (female.wanderCd <= 0) {
        female.wanderCd = 2.2 + Math.random() * 2.8;
        if (female.mem.get(fM.id) < 0 && fM.d < 2.6) {
          female.wanderAng = Math.atan2(female.x - fM.x, female.z - fM.z);
        } else if ((female.mated || world.sugarBoost > 0 || female.mem.get(fP.id) > 0) && Math.random() < 0.65) {
          female.wanderAng = Math.atan2(fP.x - female.x, fP.z - female.z) + (Math.random() - 0.5) * 0.8;
        } else {
          female.wanderAng += (Math.random() - 0.5) * 1.4;
        }
      }
      female.yaw = lerpAngle(female.yaw, female.wanderAng, dt * 2.0);
      female.speed = male.mode === 'sing' ? 0.35 : 0.78;
      if (!world.darkMode && Math.random() < dt * 0.045) maybeStartHop(female);
    }

    // Integrate planar movement + enforce non-clipping body separation
    male.x += Math.sin(male.yaw) * male.speed * dt;
    male.z += Math.cos(male.yaw) * male.speed * dt;
    female.x += Math.sin(female.yaw) * female.speed * dt;
    female.z += Math.cos(female.yaw) * female.speed * dt;
    separateFlies();
    keepInsideArena(male);
    keepInsideArena(female);
  }

  // Faint cVA aura follows mated female
  cvaMistMesh.position.set(female.x, 0.05, female.z);
  cvaMistMesh.material.opacity = female.mated ? 0.12 + 0.06 * Math.sin(nowMs * 0.004) : 0.0;

  // --- PUSH REAL PHYSICAL SENSORY Hz TO DUAL CONNECTOME WORKER ---
  // Zero direct P1 / pC1a / GF / aDN overrides — purely physical world sensors!
  if (brainsReady && worker) {
    const isSinging = male.mode === 'sing' || male.mode === 'approach_mount' || male.mode === 'vault' || male.mode === 'mount';
    const jobHz = isSinging && distMm < 6.5
      ? Math.min(250, 250 / Math.pow(Math.max(1.2, distMm) / 1.4, 1.5)) // near-field song decay scaled to GLB footprint
      : 0;
    const cvaHzM = female.mated && distMm < 15 ? (1.0 - distMm / 15) * 200 * female.cvaCoat : 0;
    const cvaHzF = distMm < 15 ? (1.0 - distMm / 15) * 140 : 0;
    // Allow visual LC10a sight whenever female is inside front hemisphere (24 mm range)
    const lc10HzM = (distMm < 24 && relAngM < 1.35) ? (1.0 - distMm / 24) * 175 : 0;
    const dustOn = world.dustSensTimer > 0 || world.rainMode;

    worker.postMessage({
      cmd: 'sensory',
      female: {
        sag: female.mated ? 0 : 90,
        pc1a: 0, // zero override — real SAG -> pC1a -> vpoDN EM synapse!
        pc1de: (female.mode === 'reject' || female.mode === 'fend') ? 165 : 0,
        job: jobHz,
        cva: cvaHzF,
        lc10a: distMm < 18 ? 90 : 0,
        loom: loomHz,
        sugar: fPeach ? 160 : (world.sugarBoost > 0 ? 50 : 0),
        bitter: fBitter ? 160 : 0,
        dustEye: dustOn ? 145 : 0,
      },
      male: {
        lc10a: lc10HzM,
        vab3: 0, // honestly silent in brain-only EM
        p1: 0,   // zero override — pure LC10a -> P1 -> DNa02 / dPR1 EM pathway!
        cva: cvaHzM,
        dnSong: (male.mode === 'sing' && distMm < 4.8) ? 210 : 0,
        loom: loomHz,
        sugar: mPeach ? 160 : (world.sugarBoost > 0 ? 50 : 0),
        bitter: mBitter ? 160 : 0,
        dustEye: dustOn ? 140 : 0,
        dustAnt: dustOn ? 115 : 0,
      },
    });
  }

  // Update HUD chips & scene banner
  const labelsM = {
    wander: 'Foraging / Roaming', chase: 'Tracking ♀ (LC10a)', sing: 'Wing Song (dPR1/vPR6)',
    approach_mount: 'Aligning Behind ♀', vault: 'Mounting Dorsally',
    mount: world.copTransferDone ? 'Mating — Phase B' : 'Mating — Phase A Lock',
    dismount: 'Dismounting',
    groom: 'Grooming (aDN)', feed: 'Feeding Peach (MN9)', recoil: 'Backing Up (MDN)', flee: 'Escaping! (GF)', hop: 'Short Hop',
  };
  const labelsF = {
    wander: female.mated ? 'Mated — Exploring' : 'Virgin — Exploring',
    feed: 'Feeding Peach (MN9)', lay_egg: 'Laying Egg (oviDN)',
    accept: 'Accepting! (vpoDN)', reject: 'Rejecting (DNp13)', fend: 'Fencing! (aIPg)', mounted: 'Mounted (Stationary)',
    groom: 'Grooming (aDN)', recoil: 'Backing Up (MDN)', flee: 'Escaping! (GF)', hop: 'Short Hop',
  };
  $('chip-m').textContent = `♂ ${labelsM[male.mode] || male.mode}`;
  $('chip-f').textContent = `♀ ${labelsF[female.mode] || female.mode}`;

  if (male.mode === 'mount') $('scene-banner').textContent = world.copTransferDone ? 'Mating • Sperm + SP + cVA Transferred' : 'Mating • Phase A Locked Persistence';
  else if (male.mode === 'approach_mount' || male.mode === 'vault') $('scene-banner').textContent = 'MOUNTING • Smooth Alignment & Dorsal Vault';
  else if (male.mode === 'dismount') $('scene-banner').textContent = 'DISMOUNTING • Sliding Back to Ground';
  else if (loomHz > 100) $('scene-banner').textContent = 'PREDATOR SHADOW • LPLC2 → GF!';
  else if (female.mode === 'fend') $('scene-banner').textContent = 'TERRITORIAL • Female Wing-Flick (aIPg)';
  else if (male.mode === 'sing') $('scene-banner').textContent = 'COURTSHIP • Unilateral 90° Wing Song';
  else if (female.mode === 'reject') $('scene-banner').textContent = 'NON-MATING • Mated Female Rejection';
  else if (female.mode === 'lay_egg') $('scene-banner').textContent = 'POST-MATING • Egg Laying on Peach';
  else if (male.mode === 'groom' || female.mode === 'groom') $('scene-banner').textContent = 'GROOMING • Wings, Legs & Antennae';
  else if (world.darkMode) $('scene-banner').textContent = 'PITCH DARK • EPG 4-Basin Hold';
  else if (mPeach || fPeach) $('scene-banner').textContent = 'FORAGING • Ripe Peach Nectar';
  else $('scene-banner').textContent = female.mated ? 'NON-MATING TERRARIUM LIFE' : 'LIVING TERRARIUM • Exploring';
}

// -----------------------------------------------------------------------------
// Pose Articulated PBR Flies (Accurate Dorsal Mount, Wing Song, Grooming!)
// -----------------------------------------------------------------------------
function poseFly(fly, t, dt, isMale) {
  if (!fly.root) return;
  const mb = isMale ? (fly.mountBlend || 0) : 0;
  const arcLift = (isMale && fly.mode === 'vault')
    ? Math.sin(Math.PI * fly.vaultT) * 0.25
    : ((isMale && fly.mode === 'dismount') ? Math.sin(Math.PI * fly.dismountT) * 0.16 : 0);
  const groundY = (isMale && mb > 0.001) ? peachSurfaceY(female.x, female.z) : peachSurfaceY(fly.x, fly.z);
  let hopLift = 0;
  if (fly.mode === 'hop' && fly.hopTimer > 0) {
    const u = 1.0 - fly.hopTimer / fly.hopDur;
    hopLift = 4.0 * fly.hopHeight * u * (1.0 - u);
  }
  const targetY = (isMale && mb > 0.001)
    ? (groundY + 0.90 * mb + arcLift)
    : (fly.mode === 'flee' ? groundY + 0.25 + Math.abs(Math.sin(t * 14)) * 0.35 : groundY + hopLift);
  // +X is forward (head), +Y is up -> positive rotation.z pitches HEAD UP cleanly above female!
  const targetPitch = (isMale && mb > 0.001)
    ? (0.34 * mb)
    : (fly.mode === 'hop' ? 0.18 : (!isMale && fly.layPhase === 'deposit' ? -0.14 : 0));

  let tLwY = 0.04, tLwZ = 0, tRwY = -0.04, tRwZ = 0;
  if (isMale && fly.mode === 'sing') {
    const ext = 1.15 + 0.14 * Math.sin(t * 58); // unilateral ~90 deg buzzing wing!
    if (fly.singSide >= 0) { tLwY = ext; tLwZ = 0.18; }
    else { tRwY = -ext; tRwZ = -0.18; }
  } else if (!isMale && fly.mode === 'fend') {
    const fl = Math.abs(Math.sin(t * 36)) * 0.55;
    tLwY = 0.62 + fl; tLwZ = 0.28; tRwY = -0.62 - fl; tRwZ = -0.28;
  } else if (fly.mode === 'hop') {
    const flap = Math.sin(t * 62) * 0.65;
    tLwY = 0.36; tLwZ = 0.42 + flap * 0.5; tRwY = -0.36; tRwZ = -0.42 - flap * 0.5;
  } else if (!isMale && (fly.mode === 'accept' || fly.mode === 'mounted')) {
    tLwY = 0.44; tLwZ = 0.10; tRwY = -0.44; tRwZ = -0.10;
  } else if (!isMale && fly.layPhase === 'deposit') {
    tLwY = 0.18; tRwY = -0.18; // slightly parted wings while curving abdomen into fruit
  } else if (fly.mode === 'flee') {
    const flap = Math.sin(t * 48) * 0.6;
    tLwY = 0.3; tLwZ = 0.4 + flap * 0.5; tRwY = -0.3; tRwZ = -0.4 - flap * 0.5;
  } else if (fly.mode === 'groom') {
    const buzz = Math.sin(t * 18) * 0.12;
    tLwY = 0.22 + buzz; tRwY = -0.22 - buzz;
  }

  let tAbd3 = 0, tAbd5 = 0;
  if (isMale && (mb > 0.05 || fly.mode === 'approach_mount')) {
    const c = fly.mode === 'approach_mount' ? 0.25 : mb;
    tAbd3 = 0.42 * c; tAbd5 = 0.52 * c;
  } else if (!isMale && fly.layPhase === 'deposit') {
    // Sharp real ovipositor bend downward into the soft peach flesh with rhythmic pulses!
    const pulse = 0.07 * Math.sin(t * 11);
    tAbd3 = 0.58 + pulse;
    tAbd5 = 0.72 + pulse;
  } else if (!isMale && fly.layPhase === 'probe') {
    tAbd3 = 0.16; tAbd5 = 0.18;
  } else if (!isMale && fly.mode === 'reject') {
    tAbd3 = -0.26 + Math.sin(t * 16) * 0.08;
  }

  const tHeadZ = (fly.mode === 'feed' || fly.layPhase === 'probe') ? -0.34 - Math.sin(t * 8) * 0.06 : 0;
  const tClasp = isMale ? mb : 0;

  // Exponential pose smoothing (eliminates 1-frame snaps on every joint!)
  const k = 1.0 - Math.exp(-Math.max(0.001, dt) * 12.0);
  const p = fly.pose;
  p.baseY += (targetY - p.baseY) * (isMale && (fly.mode === 'vault' || fly.mode === 'dismount') ? 1.0 : k);
  p.pitchZ += (targetPitch - p.pitchZ) * (isMale && (fly.mode === 'vault' || fly.mode === 'dismount') ? 1.0 : k);
  p.lwY += (tLwY - p.lwY) * k;
  p.lwZ += (tLwZ - p.lwZ) * k;
  p.rwY += (tRwY - p.rwY) * k;
  p.rwZ += (tRwZ - p.rwZ) * k;
  p.abd3 += (tAbd3 - p.abd3) * k;
  p.abd5 += (tAbd5 - p.abd5) * k;
  p.headZ += (tHeadZ - p.headZ) * k;
  p.clasp += (tClasp - p.clasp) * k;

  fly.root.position.set(fly.x, p.baseY, fly.z);
  fly.root.rotation.order = 'YXZ';
  fly.root.rotation.y = fly.yaw - Math.PI * 0.5;
  fly.root.rotation.z = p.pitchZ;
  fly.root.rotation.x = 0;

  setJointRot(fly, 'l_wing', 0, p.lwY, p.lwZ);
  setJointRot(fly, 'r_wing', 0, p.rwY, p.rwZ);
  setJointRot(fly, 'c_abdomen3', 0, 0, p.abd3);
  setJointRot(fly, 'c_abdomen5', 0, 0, p.abd5);
  setJointRot(fly, 'c_head', 0, 0, p.headZ);

  // Distance-integrated tripod gait: feet lock planted at speed=0, step in lockstep when moving!
  fly.walkPhase = (fly.walkPhase || 0) + fly.speed * dt * 16.0;
  const walkAmp = Math.abs(fly.speed) > 0.01 ? Math.min(1.0, Math.abs(fly.speed) / 0.50) : 0;
  const legNames = ['lf', 'lm', 'lh', 'rf', 'rm', 'rh'];
  const ph = [0, Math.PI, 0, Math.PI, 0, Math.PI];
  legNames.forEach((lg, i) => {
    if (fly.mode === 'groom' && (lg === 'lf' || lg === 'rf')) {
      setJointRot(fly, `${lg}_coxa`, -0.35, lg === 'lf' ? 0.35 : -0.35, -0.75 + 0.24 * Math.sin(t * 16 + i));
    } else if (isMale && (fly.mode === 'sing' || fly.mode === 'approach_mount') && lg === 'lf') {
      setJointRot(fly, `${lg}_coxa`, 0, 0.35, -0.45 + 0.3 * Math.sin(t * 14));
    } else if (isMale && p.clasp > 0.15 && (lg === 'lf' || lg === 'rf')) {
      const c = p.clasp;
      setJointRot(fly, `${lg}_coxa`, 0.2 * c, (lg === 'lf' ? 0.4 : -0.4) * c, -0.65 * c);
    } else if (!isMale && fly.mode === 'reject' && (lg === 'lh' || lg === 'rh')) {
      setJointRot(fly, `${lg}_coxa`, 0, 0, 0.5 * Math.abs(Math.sin(t * 18)));
    } else {
      const sw = Math.sin(fly.walkPhase + ph[i]) * walkAmp * 0.26;
      const lift = Math.max(0, Math.cos(fly.walkPhase + ph[i])) * walkAmp * 0.16;
      setJointRot(fly, `${lg}_coxa`, 0, sw, 0);
      setJointRot(fly, `${lg}_femur`, 0, 0, -lift);
    }
  });
}

function maybeStartHop(fly) {
  const ang = fly.yaw + (Math.random() - 0.5) * 0.5;
  const dist = 1.3 + Math.random() * 1.4;
  let tx = fly.x + Math.sin(ang) * dist;
  let tz = fly.z + Math.cos(ang) * dist;
  const r = Math.hypot(tx, tz);
  if (r > ARENA_R - 0.9) { tx *= (ARENA_R - 0.9) / r; tz *= (ARENA_R - 0.9) / r; }
  fly.hopStart = { x: fly.x, z: fly.z };
  fly.hopEnd = { x: tx, z: tz };
  fly.hopDur = 0.50 + Math.random() * 0.18;
  fly.hopTimer = fly.hopDur;
  fly.hopHeight = 0.55 + Math.random() * 0.30;
  fly.yaw = Math.atan2(tx - fly.x, tz - fly.z);
  gymAudio.playWingBuzz(0.55);
}

function setDarkMode(on, msg = null) {
  world.darkMode = !!on;
  const btn = $('act-dark');
  if (btn) {
    btn.textContent = world.darkMode ? '☀️ Day' : '🌑 Dark';
    btn.classList.toggle('is-dark', world.darkMode);
  }
  const hud = $('compass-hud');
  if (hud) hud.classList.toggle('is-dark', world.darkMode);
  if (world.darkMode) compassState.darkElapsed = 0;
  if (msg) toast(msg);
}

function drawCompassHud(dt) {
  if (!compassCv) {
    compassCv = $('compass-canvas');
    if (compassCv) compassCtx = compassCv.getContext('2d');
  }
  if (!compassCtx) return;
  const headingDeg = ((THREE.MathUtils.radToDeg(male.yaw) % 360) + 360) % 360;
  if (!world.darkMode) {
    // Daylight visual landmark lock tracks real male heading cleanly
    const diff = ((headingDeg - compassState.bumpDeg + 540) % 360) - 180;
    compassState.bumpDeg = (compassState.bumpDeg + diff * Math.min(1, dt * 6.0) + 360) % 360;
    compassState.R += (0.85 - compassState.R) * Math.min(1, dt * 4.0);
  } else {
    // Pitch darkness: V4.11b slow NMDA persistence + drift toward 4 discrete connectome basins (0/90/180/315°)
    compassState.darkElapsed += dt;
    let bestB = DARK_BASINS_DEG[0], bestDist = 999;
    for (const b of DARK_BASINS_DEG) {
      const d = Math.abs(((b - compassState.bumpDeg + 540) % 360) - 180);
      if (d < bestDist) { bestDist = d; bestB = b; }
    }
    const bDiff = ((bestB - compassState.bumpDeg + 540) % 360) - 180;
    compassState.bumpDeg = (compassState.bumpDeg + bDiff * Math.min(1, dt * 0.55) + 360) % 360;
    const targetR = compassState.darkElapsed < 2.0 ? 0.80 : 0.78;
    compassState.R += (targetR - compassState.R) * Math.min(1, dt * 1.5);
  }

  const ctx = compassCtx;
  const W = compassCv.width, H = compassCv.height;
  const cx = W * 0.5, cy = H * 0.5, rO = 35, rI = 22;
  ctx.clearRect(0, 0, W, H);
  for (let i = 0; i < 8; i++) {
    const wd = i * 45;
    const a0 = (wd - 90 - 20) * Math.PI / 180;
    const a1 = (wd - 90 + 20) * Math.PI / 180;
    const diff = Math.abs(((wd - compassState.bumpDeg + 540) % 360) - 180);
    const act = Math.exp(-(diff * diff) / (2 * 34 * 34));
    const isBasin = DARK_BASINS_DEG.includes(wd);
    ctx.beginPath();
    ctx.arc(cx, cy, rO, a0, a1);
    ctx.arc(cx, cy, rI, a1, a0, true);
    ctx.closePath();
    if (world.darkMode) {
      ctx.fillStyle = `rgba(${Math.round(70 + act * 115)}, ${Math.round(58 + act * 95)}, ${Math.round(130 + act * 120)}, ${0.28 + act * 0.68})`;
    } else {
      ctx.fillStyle = `rgba(${Math.round(35 + act * 25)}, ${Math.round(115 + act * 125)}, ${Math.round(125 + act * 95)}, ${0.24 + act * 0.72})`;
    }
    ctx.fill();
    if (isBasin) {
      ctx.strokeStyle = world.darkMode ? 'rgba(216,180,254,0.65)' : 'rgba(253,230,138,0.40)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }
  // Heading needle
  const na = (compassState.bumpDeg - 90) * Math.PI / 180;
  ctx.strokeStyle = '#fde68a';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(na) * (rO - 2), cy + Math.sin(na) * (rO - 2));
  ctx.stroke();
  ctx.fillStyle = '#fff';
  ctx.beginPath(); ctx.arc(cx, cy, 2.5, 0, Math.PI * 2); ctx.fill();

  const degEl = $('ch-deg');
  const modeEl = $('ch-mode');
  if (degEl) degEl.textContent = `${Math.round(compassState.bumpDeg)}° • R=${compassState.R.toFixed(2)}`;
  if (modeEl) modeEl.textContent = world.darkMode ? 'Dark NMDA • 4-Basin (V4.11b)' : 'Sun Lock (Visual ER)';
}

function updateCamera(dt) {
  if (camMode === 'wide') return;
  const target = new THREE.Vector3();
  const desired = new THREE.Vector3();
  if (camMode === 'pair') {
    const mx = (male.x + female.x) * 0.5;
    const mz = (male.z + female.z) * 0.5;
    target.set(mx, 0.35, mz);
    desired.set(mx + 1.8, 2.2, mz + 3.4);
  } else if (camMode === 'male') {
    target.set(male.x, 0.3, male.z);
    desired.set(male.x + 1.6, 1.8, male.z + 2.8);
  } else if (camMode === 'female') {
    target.set(female.x, 0.3, female.z);
    desired.set(female.x - 1.6, 1.8, female.z + 2.8);
  }
  controls.target.lerp(target, dt * 3.5);
  camera.position.lerp(desired, dt * 2.2);
}

function updateMatedBtn() {
  const b = $('act-mated');
  b.textContent = female.mated ? '♀ Mated (cVA)' : '♀ Virgin';
  b.classList.toggle('is-mated', female.mated);
}

let lastFrame = performance.now();
let animT = 0;

function animate(nowMs) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.001, (nowMs - lastFrame) * 1e-3));
  lastFrame = nowMs;
  animT += dt;

  stepWorld(dt, nowMs);
  poseFly(male, animT, dt, true);
  poseFly(female, animT, dt, false);

  // Feed live gym reward/punishment events into the Zoomable Synapse Microscope (runs even when closed!)
  if (synapseScope) {
    const mPN = nearestAnyPatch(PEACH_POS, PEACH_R, 'p0', extraPeaches, male.x, male.z);
    const fPN = nearestAnyPatch(PEACH_POS, PEACH_R, 'p0', extraPeaches, female.x, female.z);
    const mBN = nearestAnyPatch(BITTER_POS, BITTER_R, 'm0', extraMolds, male.x, male.z);
    const fBN = nearestAnyPatch(BITTER_POS, BITTER_R, 'm0', extraMolds, female.x, female.z);
    const mPeachNow = mPN.d < mPN.r;
    const fPeachNow = fPN.d < fPN.r;
    const mBitterNow = mBN.d < mBN.r;
    const fBitterNow = fBN.d < fBN.r;
    synapseScope.step(
      dt,
      {
        pam: mPeachNow ? 0.95 : (world.sugarBoost > 0 ? 0.35 : 0),
        ppl1: (mBitterNow || male.mode === 'flee') ? 0.95 : 0,
        kcPeach: (mPeachNow || world.sugarBoost > 0) ? 0.9 : 0.08,
        kcThreat: (mBitterNow || male.mode === 'flee') ? 0.9 : 0.05,
      },
      {
        pam: fPeachNow ? 0.95 : (world.sugarBoost > 0 ? 0.35 : 0),
        ppl1: (fBitterNow || female.mode === 'flee' || female.mode === 'reject') ? 0.95 : 0,
        kcPeach: (fPeachNow || world.sugarBoost > 0) ? 0.9 : 0.08,
        kcThreat: (fBitterNow || female.mode === 'flee' || female.mode === 'reject') ? 0.9 : 0.05,
      }
    );
  }

  // Subtle floating dust motes, nectar shimmer, and full Egg -> Larva -> Pupa -> Eclosion lifecycle
  if (dustMotes) dustMotes.rotation.y = animT * 0.025;
  if (peachAromaRing) peachAromaRing.material.opacity = 0.10 + (world.sugarBoost > 0 ? 0.22 : 0) + 0.05 * Math.sin(animT * 2.4);
  updateBrood(dt);

  updateCamera(dt);
  controls.update();
  renderer.render(scene, camera);

  // Render live 3D dual brains cloud + real synaptic firing lines!
  if (bRenderer && bScene && bCamera) {
    decayBrainBeams(mBeams, dt);
    decayBrainBeams(fBeams, dt);
    if (mCloud) {
      mCloud.rotation.x = 0.22;
      mCloud.rotation.y = animT * 0.36;
      mCloud.visible = (bViewMode === 'both' || bViewMode === 'male');
      mCloud.position.x = bViewMode === 'both' ? -1.35 : 0;
    }
    if (fCloud) {
      fCloud.rotation.x = 0.22;
      fCloud.rotation.y = -animT * 0.36;
      fCloud.visible = (bViewMode === 'both' || bViewMode === 'female');
      fCloud.position.x = bViewMode === 'both' ? 1.35 : 0;
    }
    if (bControls) bControls.update();
    bRenderer.render(bScene, bCamera);
  }

  // Update standalone clickable Child Maturing Brain window + live EPG Neural Compass Ring
  drawCompassHud(dt);
  updateChildBrain(dt);
}

function wireUI() {
  $('act-sugar').addEventListener('click', () => {
    world.sugarBoost = 8.0;
    male.wanderAng = Math.atan2(PEACH_POS.x - male.x, PEACH_POS.y - male.z);
    female.wanderAng = Math.atan2(PEACH_POS.x - female.x, PEACH_POS.y - female.z);
    if (world.dropTool === 'peach') {
      world.dropTool = null; dropToolTimer = 0; updateDropButtons();
      toast('🍑 Peach drop cancelled.');
    } else {
      world.dropTool = 'peach'; dropToolTimer = 10.0; updateDropButtons();
      toast('🍑 Peach aroma wafting — click anywhere on the soil to drop an extra slice (10 s)!');
    }
  });
  $('act-bitter').addEventListener('click', () => {
    if (world.dropTool === 'mold') {
      world.dropTool = null; dropToolTimer = 0; updateDropButtons();
      toast('🧪 Mold drop cancelled.');
    } else {
      world.dropTool = 'mold'; dropToolTimer = 10.0; updateDropButtons();
      toast('🧪 Mold drop armed — click anywhere on the soil to drop a bitter patch (10 s)!');
    }
  });
  $('act-dust').addEventListener('click', triggerDust);
  const rainBtn = $('act-rain');
  if (rainBtn) {
    rainBtn.addEventListener('click', () => {
      world.rainMode = !world.rainMode;
      rainBtn.classList.toggle('is-rain', world.rainMode);
      rainBtn.textContent = world.rainMode ? '🌤️ Clear' : '🌧️ Rain';
      toast(world.rainMode
        ? '🌧️ Rain shower ON — falling droplets trigger real hydrophobic aDN grooming!'
        : '🌤️ Rain cleared.');
    });
  }
  $('act-loom').addEventListener('click', triggerPredator);
  const darkBtn = $('act-dark');
  if (darkBtn) {
    darkBtn.addEventListener('click', () => {
      world.darkAutoTimer = 0;
      setDarkMode(
        !world.darkMode,
        !world.darkMode
          ? '🌑 Pitch darkness ON — EPG compass runs V4.11b slow-NMDA 4-basin hold (0/90/180/315°)!'
          : '☀️ Daylight restored — EPG compass snaps back to visual Sun Lock!'
      );
    });
  }
  $('act-mated').addEventListener('click', () => {
    female.mated = !female.mated;
    female.matedTimer = female.mated ? MATED_WINDOW_S : 0;
    female.cvaCoat = female.mated ? 1.0 : 0.0;
    female.receptivity = 0;
    updateMatedBtn();
    toast(female.mated
      ? '♀ Set Mated: SAG/pC1a OFF + faint male cVA coat (watch non-mating rejection!).'
      : '♀ Set Virgin: SAG/pC1a ON (ready to integrate male wing song via vpoDN!).');
  });
  $('act-nudge').addEventListener('click', nudgeEncounter);
  $('act-syn').addEventListener('click', () => {
    if (!synapseScope) return;
    synapseScope.toggle();
    $('act-syn').classList.toggle('active', synapseScope.open);
  });
  $('syn-close').addEventListener('click', () => $('act-syn').classList.remove('active'));
  $('act-auto').addEventListener('click', (e) => {
    world.autoLife = !world.autoLife;
    e.currentTarget.classList.toggle('active', world.autoLife);
  });
  $('act-audio').addEventListener('click', (e) => {
    gymAudio.setEnabled(!gymAudio.enabled);
    e.currentTarget.textContent = gymAudio.enabled ? '🔊' : '🔇';
    if (gymAudio.enabled) {
      gymAudio.playFoley('peach');
      toast('🔊 Audio ON — sunlit breeze, rain droplets, night crickets & authentic pulse+sine wing song!');
    }
  });
  $('cam-seg').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      $('cam-seg').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      camMode = b.dataset.cam;
      if (camMode === 'wide') {
        camera.position.set(0.8, 6.2, 10.6);
        controls.target.set(0, 0.5, 0);
      }
    });
  });
  $('brain-view-seg').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      $('brain-view-seg').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      bViewMode = b.dataset.bview;
      $('bc-labels').style.opacity = bViewMode === 'both' ? '1' : '0.45';
      bCamera.position.set(0, 0.35, bViewMode === 'both' ? 4.4 : 2.8);
      if (bControls) bControls.target.set(0, 0, 0);
    });
  });
  $('btn-expand-brain').addEventListener('click', () => {
    const dock = $('brain-dock');
    dock.classList.remove('collapsed');
    $('btn-collapse-brain').textContent = '–';
    const ex = dock.classList.toggle('expanded');
    $('btn-expand-brain').textContent = ex ? '⤡' : '⤢';
    setTimeout(() => resizeBrainCanvas(), 40);
  });
  $('btn-collapse-brain').addEventListener('click', () => {
    const dock = $('brain-dock');
    dock.classList.remove('expanded');
    $('btn-expand-brain').textContent = '⤢';
    const c = dock.classList.toggle('collapsed');
    $('btn-collapse-brain').textContent = c ? '+' : '–';
  });

  // Child Maturing Brain window controls + #chip-brood shortcut + 3D click raycaster on broodGroup
  const cbClose = $('cb-close');
  if (cbClose) cbClose.addEventListener('click', closeChildBrain);
  const broodBtn = $('chip-brood');
  if (broodBtn) {
    broodBtn.addEventListener('click', () => {
      const target = firstbornChild || offspringFlies.find((f) => !f.departing) || larvae[0];
      if (target) {
        openChildBrain(target);
      } else {
        toast('🥚 No hatched child yet — wait for an egg to hatch (or click Encounter)!');
      }
    });
  }
  renderer.domElement.addEventListener('pointerdown', (e) => {
    ptrDownXY.x = e.clientX;
    ptrDownXY.y = e.clientY;
  });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (Math.hypot(e.clientX - ptrDownXY.x, e.clientY - ptrDownXY.y) > 6) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNdc, camera);
    if (world.dropTool && groundMesh) {
      const gHits = raycaster.intersectObject(groundMesh);
      if (gHits.length) {
        const pt = gHits[0].point;
        const r = Math.hypot(pt.x, pt.z);
        const x = r > ARENA_R - 1.15 ? (pt.x / r) * (ARENA_R - 1.15) : pt.x;
        const z = r > ARENA_R - 1.15 ? (pt.z / r) * (ARENA_R - 1.15) : pt.z;
        const tool = world.dropTool;
        world.dropTool = null; dropToolTimer = 0; updateDropButtons();
        if (tool === 'peach') {
          dropExtraPeach(x, z);
          gymAudio.playFoley('peach');
          toast('🍑 Dropped extra peach slice — flies stamp emerald +PAM MB memory on visit!');
        } else {
          dropExtraMold(x, z);
          gymAudio.playFoley('mold');
          toast('🧪 Dropped bitter mold patch — flies stamp crimson -PPL1 memory & steer around!');
        }
        return;
      }
    }
    if (!broodGroup) return;
    const hits = raycaster.intersectObjects(broodGroup.children, true);
    for (const h of hits) {
      let obj = h.object;
      while (obj) {
        if (obj.userData && obj.userData.broodRef) {
          openChildBrain(obj.userData.broodRef);
          return;
        }
        obj = obj.parent;
      }
    }
  });
}

initTerrarium();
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
initBrainWorker();
loadLarvaConnectomeBin();
requestAnimationFrame(animate);
