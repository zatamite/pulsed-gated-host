// gymMain.js — Living Dual-Fly Gym v10.0
// Sunlit naturalistic 3D terrarium hosting Male (MaleCNS v1.0) + Female (FlyWire v783)
// running BOTH real EM sub-connectomes live in dualBrainWorker.js.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { SynapseMicroscope } from './synapseMicroscope.js';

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
let cvaMistMesh;
let peachAromaRing;
let dustMotes;
let synapseScope = null;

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
  pose: makePose(),
  root: null, model: null, joints: {}, restQuats: {},
};

const female = {
  x: 1.8, z: 1.1, yaw: -2.0, speed: 0,
  mode: 'wander',       // wander | feed | accept | reject | mounted | groom | recoil | flee | lay_egg
  mated: false,
  matedTimer: 0,
  cvaCoat: 0.0,         // 0..1 volatile male cVA transferred during copulation
  receptivity: 0.0,     // integrates real JO-B song spikes (resets when mated)
  rejectCd: 0,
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
  pose: makePose(),
  root: null, model: null, joints: {}, restQuats: {},
};

// Shared world events
const world = {
  autoLife: true,
  autoCd: 9.0,
  predActive: false,
  predT: 0,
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

// WebAudio optional wing song
let audioOn = false;
let audioCtx = null;
let lastSongBeep = 0;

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
  renderer.toneMappingExposure = 1.05;
  wrap.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = makeSkyTexture();
  scene.fog = new THREE.FogExp2(0xe4d7b2, 0.019);

  camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 90);
  camera.position.set(0.8, 6.2, 10.6);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.target.set(0, 0.5, 0);
  controls.minDistance = 2.6;
  controls.maxDistance = 19.0;
  controls.maxPolarAngle = Math.PI * 0.47;

  // Golden-hour natural 3-point lighting
  scene.add(new THREE.HemisphereLight(0xfef7d6, 0x2f3b26, 1.15));
  const sun = new THREE.DirectionalLight(0xfff0c4, 2.55);
  sun.position.set(9, 13, 6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 2;
  sun.shadow.camera.far = 36;
  const sc = 11;
  sun.shadow.camera.left = -sc; sun.shadow.camera.right = sc;
  sun.shadow.camera.top = sc; sun.shadow.camera.bottom = -sc;
  sun.shadow.bias = -0.0005;
  scene.add(sun);

  const fill = new THREE.DirectionalLight(0xbde0ff, 0.62);
  fill.position.set(-7, 5, -6);
  scene.add(fill);
  const rimLight = new THREE.DirectionalLight(0xffd79a, 0.65);
  rimLight.position.set(-4, 4, -9);
  scene.add(rimLight);

  // Rich bumped soil ground dish (flat where flies walk so feet stay planted!)
  const soil = makeSoilTextures();
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(ARENA_R + 0.8, 72),
    new THREE.MeshStandardMaterial({ map: soil.map, bumpMap: soil.bumpMap, bumpScale: 0.16, roughness: 0.94, metalness: 0.02 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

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
    new THREE.MeshStandardMaterial({
      color: 0xeef8f4, roughness: 0.08, metalness: 0.15,
      transparent: true, opacity: 0.11, side: THREE.DoubleSide, depthWrite: false,
    })
  );
  glassWall.position.y = 0.72;
  scene.add(glassWall);

  const glassLip = new THREE.Mesh(
    new THREE.TorusGeometry(ARENA_R + 0.62, 0.045, 10, 72),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.06, metalness: 0.3, transparent: true, opacity: 0.35 })
  );
  glassLip.rotation.x = Math.PI / 2;
  glassLip.position.y = 1.40;
  scene.add(glassLip);

  // Photorealistic sliced ripe peach (radial flesh + furrowed pit + glistening nectar drops!)
  const peachGroup = new THREE.Group();
  peachGroup.position.set(PEACH_POS.x, 0, PEACH_POS.y);
  const peachTex = makePeachTexture();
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
  const dropMat = new THREE.MeshStandardMaterial({ color: 0xfff3a8, roughness: 0.04, metalness: 0.15, transparent: true, opacity: 0.78 });
  [[-0.58, 0.34, 0.075], [0.55, 0.45, 0.062], [-0.25, -0.62, 0.068], [0.68, -0.35, 0.055], [-0.72, -0.15, 0.05]].forEach(([dx, dz, r]) => {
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
  scene.add(bitterGroup);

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
  const dewMat = new THREE.MeshStandardMaterial({ color: 0xe6f9ff, roughness: 0.03, metalness: 0.25, transparent: true, opacity: 0.72 });
  [[-4.5, 0.28, 3.1], [-4.8, 0.26, 3.45], [1.7, 0.25, 4.7], [0.9, 0.25, -5.0], [-3.4, 0.27, -4.1]].forEach(([dx, dy, dz]) => {
    const dw = new THREE.Mesh(new THREE.SphereGeometry(0.055, 10, 10), dewMat);
    dw.scale.set(1.15, 0.7, 1.15);
    dw.position.set(dx, dy, dz);
    scene.add(dw);
  });

  // Eggs container (pearly translucent Drosophila eggs laid on peach by mated female!)
  eggsGroup = new THREE.Group();
  scene.add(eggsGroup);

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
    new THREE.PointsMaterial({ color: 0xfef3c7, size: 0.08, transparent: true, opacity: 0.52 })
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

  // Overhead Predator Shadow
  predatorGroup = new THREE.Group();
  predatorShadow = new THREE.Mesh(
    new THREE.CircleGeometry(2.4, 32),
    new THREE.MeshBasicMaterial({ color: 0x0b0f0a, transparent: true, opacity: 0.0, depthWrite: false })
  );
  predatorShadow.rotation.x = -Math.PI / 2;
  predatorShadow.position.y = 0.035;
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
  // Subtle halo ring on ground to quickly distinguish Male (sky) vs Female (rose)
  const halo = new THREE.Mesh(
    new THREE.RingGeometry(isMale ? 0.56 : 0.68, isMale ? 0.63 : 0.75, 32),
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
      obj.material = obj.material.clone();
      const nm = obj.name || '';
      if (nm.includes('_eye')) {
        obj.material.color.setHex(0xb91c1c);
        obj.material.emissive.setHex(0x450a0a);
        obj.material.emissiveIntensity = 0.22;
        obj.material.roughness = 0.16;
      } else if (nm.includes('_wing')) {
        obj.castShadow = false;
        obj.receiveShadow = false;
        obj.material.color.setHex(0xeef8ff);
        obj.material.transparent = true;
        obj.material.opacity = 0.42;
        obj.material.depthWrite = false;
        obj.material.side = THREE.DoubleSide;
        obj.material.roughness = 0.12;
      } else if (isMale && (nm.includes('abdomen4') || nm.includes('abdomen5') || nm.includes('abdomen6'))) {
        obj.material.color.setHex(0x13100d); // glossy solid black male rear cap
        obj.material.roughness = 0.24;
      } else if (!isMale && (nm.includes('abdomen2') || nm.includes('abdomen4') || nm.includes('abdomen6'))) {
        obj.material.color.setHex(0x3a2415); // female narrow dark tergite bands
        obj.material.roughness = 0.34;
      } else if (!isMale && (nm.includes('abdomen1') || nm.includes('abdomen3') || nm.includes('abdomen5'))) {
        obj.material.color.setHex(0xd49c54); // warm golden-tan female stripes
        obj.material.roughness = 0.30;
      } else if (isMale && (nm.includes('lf_tarsus1') || nm.includes('rf_tarsus1'))) {
        obj.material.color.setHex(0x14100d); // male-only dark sex comb region
        obj.material.roughness = 0.30;
      } else if (nm.includes('head') || nm.includes('thorax') || nm.includes('abdomen')) {
        obj.material.color.setHex(isMale ? 0xa86b2c : 0xbd803b);
        obj.material.roughness = 0.34;
      } else {
        obj.material.color.setHex(isMale ? 0x6b4320 : 0x7c4e24);
        obj.material.roughness = 0.42;
      }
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
// Audio Synthesis (Optional real Drosophila ~160 Hz Pulse + ~140 Hz Sine Hum)
// -----------------------------------------------------------------------------
function playWingSongBurst(nowMs) {
  if (!audioOn || nowMs - lastSongBeep < 140) return;
  lastSongBeep = nowMs;
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const t = audioCtx.currentTime;
  const osc = audioCtx.createOscillator();
  const g = audioCtx.createGain();
  osc.type = 'sawtooth';
  osc.frequency.setValueAtTime(165 + Math.random() * 25, t);
  g.gain.setValueAtTime(0.025, t);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.045);
  osc.connect(g).connect(audioCtx.destination);
  osc.start(t);
  osc.stop(t + 0.05);
}

// -----------------------------------------------------------------------------
// World Events & Physics Simulation (Drives Sensory Hz -> Real Brains -> Behavior)
// -----------------------------------------------------------------------------
function triggerPredator() {
  if (world.predActive) return;
  world.predActive = true;
  world.predT = 0;
  const a = Math.random() * Math.PI * 2;
  world.predStart.set(Math.cos(a) * 10, Math.sin(a) * 10);
  world.predEnd.set(-Math.cos(a) * 10, -Math.sin(a) * 10);
  if (male.mode === 'mount' && world.copTimer < COP_PHASE_A_S) {
    toast('🦅 Predator shadow! Phase A (<6 min bio) — male REFUSES to break off!');
  } else if (male.mode === 'mount') {
    toast('🦅 Predator shadow! Phase B (post-transfer) — pair breaks off & flees!');
  } else {
    toast('🦅 Predator shadow sweeping overhead — watch LPLC2 → GF escape!');
  }
}

function triggerDust() {
  world.dustActive = true;
  world.dustT = 0;
  // Sensory-only! Real BM_InOm + JO_groom -> aDN spikes trigger grooming (zero direct timer cheat!)
  world.dustSensTimer = 3.2;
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

  // Keep every deposited egg firmly inside the soft peach flesh (never beside the rim!)
  let ex = customX !== null ? customX : (female.x - Math.sin(female.yaw) * 0.52);
  let ez = customZ !== null ? customZ : (female.z - Math.cos(female.yaw) * 0.52);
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
  eggGroup.scale.setScalar(0.25); // smooth emerge pop!
  eggsGroup.add(eggGroup);
  eggMeshes.push(eggGroup);
  toast('🥚 Egg deposited in peach with twin dorsal breathing filaments (oviDN)!');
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
  if (world.autoLife) {
    world.autoCd -= dt;
    if (world.autoCd <= 0) {
      world.autoCd = 14 + Math.random() * 12;
      const roll = Math.random();
      if (roll < 0.34) triggerPredator();
      else if (roll < 0.62) triggerDust();
      else if (roll < 0.84) { world.sugarBoost = 6.0; toast('🍑 Warm peach aroma wafting through terrarium…'); }
      else if (male.mode !== 'mount' && female.mated) spawnEgg();
    }
  }
  world.sugarBoost = Math.max(0, world.sugarBoost - dt);
  world.bitterPulse = Math.max(0, world.bitterPulse - dt);
  world.encounterCd = Math.max(0, world.encounterCd - dt);
  world.dustSensTimer = Math.max(0, world.dustSensTimer - dt);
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

  // Predator swooping shadow physics
  let loomHz = 0;
  if (world.predActive) {
    world.predT += dt * 0.36;
    const p = THREE.MathUtils.clamp(world.predT, 0, 1);
    const sx = THREE.MathUtils.lerp(world.predStart.x, world.predEnd.x, p);
    const sz = THREE.MathUtils.lerp(world.predStart.y, world.predEnd.y, p);
    predatorShadow.position.set(sx, 0.035, sz);
    predatorShadow.material.opacity = Math.sin(p * Math.PI) * 0.56;
    const dPredM = Math.hypot(male.x - sx, male.z - sz);
    const dPredF = Math.hypot(female.x - sx, female.z - sz);
    if (Math.min(dPredM, dPredF) < 3.6) loomHz = 175;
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

  // Food/bitter proximity
  const mPeach = Math.hypot(male.x - PEACH_POS.x, male.z - PEACH_POS.y) < PEACH_R;
  const fPeach = Math.hypot(female.x - PEACH_POS.x, female.z - PEACH_POS.y) < PEACH_R;
  const mBitter = Math.hypot(male.x - BITTER_POS.x, male.z - BITTER_POS.y) < BITTER_R;
  const fBitter = Math.hypot(female.x - BITTER_POS.x, female.z - BITTER_POS.y) < BITTER_R;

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
      male.x = female.x - Math.sin(female.yaw) * 1.15;
      male.z = female.z - Math.cos(female.yaw) * 1.15;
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
      // Keep male locked strictly on female's dorsal rear half, SAME heading!
      female.mode = 'mounted';
      male.mountBlend = 1.0;
      male.x = female.x - Math.sin(female.yaw) * 0.28;
      male.z = female.z - Math.cos(female.yaw) * 0.28;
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
      female.speed = Math.max(0, female.speed - dt * 1.5);
      const sx = female.x - Math.sin(female.yaw) * 0.92;
      const sz = female.z - Math.cos(female.yaw) * 0.92;
      const dStage = Math.hypot(sx - male.x, sz - male.z);
      const angToStage = Math.atan2(sx - male.x, sz - male.z);
      if (dStage > 0.22) {
        male.yaw = lerpAngle(male.yaw, angToStage, dt * 6.5);
        male.speed = Math.min(1.35, Math.max(0.45, dStage * 1.6));
        male.x += Math.sin(male.yaw) * male.speed * dt;
        male.z += Math.cos(male.yaw) * male.speed * dt;
      } else {
        male.speed = 0.20;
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
    const tx = female.x - Math.sin(female.yaw) * 0.28;
    const tz = female.z - Math.cos(female.yaw) * 0.28;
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
    const sx = female.x - Math.sin(female.yaw) * 0.28;
    const sz = female.z - Math.cos(female.yaw) * 0.28;
    const ex = female.x - Math.sin(female.yaw) * 1.18;
    const ez = female.z - Math.cos(female.yaw) * 1.18;
    male.x = THREE.MathUtils.lerp(sx, ex, s);
    male.z = THREE.MathUtils.lerp(sz, ez, s);
    male.yaw = female.yaw;
    male.mountBlend = 1.0 - s;
    male.speed = -0.35;
    female.mode = 'wander';
    female.speed = 0.05;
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
    }
    if (fCmd.fleeOn && female.fleeTimer <= 0) {
      female.fleeTimer = 1.8;
      female.wanderAng = Math.atan2(female.x - predatorShadow.position.x, female.z - predatorShadow.position.z);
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
    } else if (canCourt && distMm < 20.0 && world.encounterCd <= 0 && (mCmd.chaseOn || mCmd.songOn || distMm < 3.6)) {
      if (distMm < 3.6 && (fRates.vpoDN || 0) < 10.0 && ((fRates.JO_B || 0) > 45.0 || cvaHigh) && female.rejectCd <= 0) {
        // Real mated-state EM flip: FlyWire v783 vpoDN dropped to 0 Hz while JO-B/cVA fired!
        female.rejectCd = 9.0;
        female.mode = 'reject';
        female.recoilTimer = 1.5;
        female.wanderAng = Math.atan2(female.x - male.x, female.z - male.z);
        male.recoilTimer = 1.8;
        male.wanderAng = male.yaw + Math.PI * 0.85;
        world.encounterCd = 10.0;
        toast('♀ Non-mating rejection: v783 vpoDN=0 Hz + DA1 cVA brake!');
      } else if (distMm < 3.6 && mCmd.songOn) {
        male.mode = 'sing';
        male.speed = distMm > 1.8 ? 0.82 : 0.22;
        male.yaw = lerpAngle(male.yaw, angMtoF, dt * 7);
        male.singSide = wrapAngle(angMtoF - male.yaw) >= 0 ? 1 : -1;
        playWingSongBurst(nowMs);
        // Female receptivity ONLY climbs when REAL FlyWire v783 vpoDN > 22 Hz AND JO_B > 45 Hz!
        if ((fRates.vpoDN || 0) > 22.0 && (fRates.JO_B || 0) > 45.0) {
          const songRate = 1.0 / Math.pow(Math.max(0.8, distMm) / 2.0, 1.3);
          female.receptivity = Math.min(1.2, female.receptivity + dt * 0.16 * songRate);
          if (female.receptivity > 0.55) female.mode = 'accept';
          if (female.receptivity >= 0.85 && distMm < 4.0) {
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
      male.speed = 0.08;
    } else {
      male.mode = 'wander';
      male.wanderCd -= dt;
      if (male.wanderCd <= 0) {
        male.wanderCd = 2.0 + Math.random() * 2.5;
        if (male.refractTimer > 0 && Math.random() < 0.6) {
          male.wanderAng = Math.atan2(PEACH_POS.x - male.x, PEACH_POS.y - male.z) + (Math.random() - 0.5) * 0.7;
        } else {
          male.wanderAng += (Math.random() - 0.5) * 1.6;
        }
      }
      male.yaw = lerpAngle(male.yaw, male.wanderAng, dt * 2.2);
      male.speed = 0.85;
    }

    // Female state decision (escape/groom/accept gated by real EM!)
    if (female.fleeTimer > 0) {
      female.mode = 'flee';
      female.speed = 3.2;
      female.yaw = lerpAngle(female.yaw, female.wanderAng, dt * 8);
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
      female.speed = 0.08;
    } else if (female.layActive) {
      // Realistic 3-phase Drosophila oviposition on the ripe peach!
      female.layT += dt;
      female.mode = 'lay_egg';
      if (female.layT < 1.15) {
        female.layPhase = 'probe';
        female.speed = 0.04;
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
      female.speed = 0.08;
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
    } else {
      female.mode = 'wander';
      female.receptivity = Math.max(0, female.receptivity - dt * 0.05);
      female.wanderCd -= dt;
      if (female.wanderCd <= 0) {
        female.wanderCd = 2.2 + Math.random() * 2.8;
        if ((female.mated || world.sugarBoost > 0) && Math.random() < 0.65) {
          female.wanderAng = Math.atan2(PEACH_POS.x - female.x, PEACH_POS.y - female.z) + (Math.random() - 0.5) * 0.8;
        } else {
          female.wanderAng += (Math.random() - 0.5) * 1.4;
        }
      }
      female.yaw = lerpAngle(female.yaw, female.wanderAng, dt * 2.0);
      female.speed = male.mode === 'sing' ? 0.35 : 0.78;
    }

    // Integrate planar movement
    male.x += Math.sin(male.yaw) * male.speed * dt;
    male.z += Math.cos(male.yaw) * male.speed * dt;
    female.x += Math.sin(female.yaw) * female.speed * dt;
    female.z += Math.cos(female.yaw) * female.speed * dt;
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
    const jobHz = isSinging && distMm < 5.6
      ? Math.min(250, 250 / Math.pow(Math.max(0.8, distMm) / 0.8, 1.8)) // steep near-field decay
      : 0;
    const cvaHzM = female.mated && distMm < 15 ? (1.0 - distMm / 15) * 200 * female.cvaCoat : 0;
    const cvaHzF = distMm < 15 ? (1.0 - distMm / 15) * 140 : 0;
    // Allow visual LC10a sight whenever female is inside front hemisphere (24 mm range)
    const lc10HzM = (distMm < 24 && relAngM < 1.35) ? (1.0 - distMm / 24) * 175 : 0;
    const dustOn = world.dustSensTimer > 0;

    worker.postMessage({
      cmd: 'sensory',
      female: {
        sag: female.mated ? 0 : 90,
        pc1a: 0, // zero override — real SAG -> pC1a -> vpoDN EM synapse!
        pc1de: female.mode === 'reject' ? 120 : 0,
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
        dnSong: (male.mode === 'sing' && distMm < 3.0) ? 210 : 0,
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
    groom: 'Grooming (aDN)', feed: 'Feeding Peach (MN9)', recoil: 'Backing Up (MDN)', flee: 'Escaping! (GF)',
  };
  const labelsF = {
    wander: female.mated ? 'Mated — Exploring' : 'Virgin — Exploring',
    feed: 'Feeding Peach (MN9)', lay_egg: 'Laying Egg (oviDN)',
    accept: 'Accepting! (vpoDN)', reject: 'Rejecting (DNp13)', mounted: 'Mounted (Stationary)',
    groom: 'Grooming (aDN)', recoil: 'Backing Up (MDN)', flee: 'Escaping! (GF)',
  };
  $('chip-m').textContent = `♂ ${labelsM[male.mode] || male.mode}`;
  $('chip-f').textContent = `♀ ${labelsF[female.mode] || female.mode}`;

  if (male.mode === 'mount') $('scene-banner').textContent = world.copTransferDone ? 'Mating • Sperm + SP + cVA Transferred' : 'Mating • Phase A Locked Persistence';
  else if (male.mode === 'approach_mount' || male.mode === 'vault') $('scene-banner').textContent = 'MOUNTING • Smooth Alignment & Dorsal Vault';
  else if (male.mode === 'dismount') $('scene-banner').textContent = 'DISMOUNTING • Sliding Back to Ground';
  else if (loomHz > 100) $('scene-banner').textContent = 'PREDATOR SHADOW • LPLC2 → GF!';
  else if (male.mode === 'sing') $('scene-banner').textContent = 'COURTSHIP • Unilateral 90° Wing Song';
  else if (female.mode === 'reject') $('scene-banner').textContent = 'NON-MATING • Mated Female Rejection';
  else if (female.mode === 'lay_egg') $('scene-banner').textContent = 'POST-MATING • Egg Laying on Peach';
  else if (male.mode === 'groom' || female.mode === 'groom') $('scene-banner').textContent = 'GROOMING • Wings, Legs & Antennae';
  else if (mPeach || fPeach) $('scene-banner').textContent = 'FORAGING • Ripe Peach Nectar';
  else $('scene-banner').textContent = female.mated ? 'NON-MATING TERRARIUM LIFE' : 'LIVING TERRARIUM • Exploring';
}

// -----------------------------------------------------------------------------
// Pose Articulated PBR Flies (Accurate Dorsal Mount, Wing Song, Grooming!)
// -----------------------------------------------------------------------------
function poseFly(fly, t, dt, isMale) {
  if (!fly.root) return;
  const mb = isMale ? (fly.mountBlend || 0) : 0;
  const arcLift = (isMale && fly.mode === 'vault') ? Math.sin(Math.PI * fly.vaultT) * 0.16 : 0;
  const targetY = (isMale && mb > 0.001)
    ? (0.52 * mb + arcLift)
    : (fly.mode === 'flee' ? 0.25 + Math.abs(Math.sin(t * 14)) * 0.35 : 0);
  const targetPitch = (isMale && mb > 0.001)
    ? (-0.34 * mb)
    : (!isMale && fly.layPhase === 'deposit' ? -0.14 : 0);

  let tLwY = 0.04, tLwZ = 0, tRwY = -0.04, tRwZ = 0;
  if (isMale && fly.mode === 'sing') {
    const ext = 1.15 + 0.14 * Math.sin(t * 58); // unilateral ~90 deg buzzing wing!
    if (fly.singSide >= 0) { tLwY = ext; tLwZ = 0.18; }
    else { tRwY = -ext; tRwZ = -0.18; }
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
    tAbd3 = 0.38 * c; tAbd5 = 0.44 * c;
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

  // Legs: tripod walk vs grooming vs foreleg tapping vs smooth dorsal clasping
  const walkAmp = Math.abs(fly.speed) > 0.15 ? Math.min(1, Math.abs(fly.speed) / 1.1) : 0;
  const spd = fly.speed < 0 ? -12 : 12;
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
      const s = Math.sin(t * spd + ph[i]) * walkAmp * 0.26;
      setJointRot(fly, `${lg}_coxa`, 0, s, 0);
      setJointRot(fly, `${lg}_femur`, 0, 0, -Math.abs(s) * 0.32);
    }
  });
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
    const mPeachNow = Math.hypot(male.x - PEACH_POS.x, male.z - PEACH_POS.y) < PEACH_R;
    const fPeachNow = Math.hypot(female.x - PEACH_POS.x, female.z - PEACH_POS.y) < PEACH_R;
    const mBitterNow = Math.hypot(male.x - BITTER_POS.x, male.z - BITTER_POS.y) < BITTER_R;
    const fBitterNow = Math.hypot(female.x - BITTER_POS.x, female.z - BITTER_POS.y) < BITTER_R;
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

  // Subtle floating dust motes, nectar shimmer, and smooth egg emerge animation
  if (dustMotes) dustMotes.rotation.y = animT * 0.025;
  if (peachAromaRing) peachAromaRing.material.opacity = 0.10 + (world.sugarBoost > 0 ? 0.22 : 0) + 0.05 * Math.sin(animT * 2.4);
  for (let i = 0; i < eggMeshes.length; i++) {
    const eg = eggMeshes[i];
    if (eg.userData.bornT < 1.0) {
      eg.userData.bornT = Math.min(1.0, eg.userData.bornT + dt * 1.4);
      const s = 0.25 + 0.75 * smoothstep(eg.userData.bornT);
      eg.scale.setScalar(s);
    }
  }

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
}

function wireUI() {
  $('act-sugar').addEventListener('click', () => {
    world.sugarBoost = 8.0;
    male.wanderAng = Math.atan2(PEACH_POS.x - male.x, PEACH_POS.y - male.z);
    female.wanderAng = Math.atan2(PEACH_POS.x - female.x, PEACH_POS.y - female.z);
    toast('🍑 Fresh ripe peach aroma — flies orienting toward sugar patch!');
  });
  $('act-bitter').addEventListener('click', () => {
    world.bitterPulse = 3.0;
    male.recoilTimer = 1.6;
    female.recoilTimer = 1.6;
    male.wanderAng = male.yaw + Math.PI;
    female.wanderAng = female.yaw + Math.PI;
    toast('🧪 Bitter quinine wave — both flies back up (MDN)!');
  });
  $('act-dust').addEventListener('click', triggerDust);
  $('act-loom').addEventListener('click', triggerPredator);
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
    audioOn = !audioOn;
    e.currentTarget.textContent = audioOn ? '🔊' : '🔇';
    if (audioOn) playWingSongBurst(performance.now() + 500);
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
requestAnimationFrame(animate);
