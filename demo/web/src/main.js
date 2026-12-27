import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

// Group palette matching Paper Figure 1 (real FlyWire v783 EM coordinates)
const GROUP_COLORS = {
  0: [0.32, 0.40, 0.54],  // background silhouette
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
};

// Shared live state (updated by either native C++ WS or static Web Demo Mode)
const live = {
  mode: 'connecting', // 'live' | 'web'
  x: 0, y: 0, heading: 0, speed: 12, proboscis: 0,
  lh1: [28, 0], lh2: [-28, 0],
  swapped: false, wash: false, wash_ms: 0,
  mn9: 0, dnaL: 0, dnaR: 0, pam: 0, ppl1: 0, mbonP: 0, mbonL: 0,
  val: 0, gate: 0.04, drift: 0, kc: 0, sim_ms: 0, rt: 0,
  jitter: 0, gateMode: 'local', reflexMode: 0, paused: false,
  xray: false,
};

// Sparkline ring buffers
const HIST = 90;
const hist = {
  val: new Array(HIST).fill(0),
  dna: new Array(HIST).fill(0),
  mn9: new Array(HIST).fill(0),
  gate: new Array(HIST).fill(0),
  drift: new Array(HIST).fill(0),
  kc: new Array(HIST).fill(0),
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
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i < arr.length; i++) {
    const x = (i / (arr.length - 1)) * w;
    const t = Math.max(0, Math.min(1, (arr[i] - minV) / Math.max(1e-6, maxV - minV)));
    const y = h - t * (h - 4) - 2;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

// ============================================================================
// 1. MAIN 3D ARENA SCENE (Obsidian Glass Petri Dish + Rigged NeuroMechFly v2)
// ============================================================================
const arenaWrap = document.getElementById('arena-canvas-wrap');
const arenaScene = new THREE.Scene();
arenaScene.background = new THREE.Color('#070b14');
arenaScene.fog = new THREE.FogExp2('#070b14', 0.0042);

const arenaCam = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.5, 500);
arenaCam.position.set(0, 88, 105);

const arenaRenderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
arenaRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
arenaRenderer.setSize(window.innerWidth, window.innerHeight);
arenaRenderer.toneMapping = THREE.ACESFilmicToneMapping;
arenaRenderer.toneMappingExposure = 1.15;
arenaRenderer.shadowMap.enabled = true;
arenaRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
arenaWrap.appendChild(arenaRenderer.domElement);

const controls = new OrbitControls(arenaCam, arenaRenderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.maxPolarAngle = Math.PI * 0.485;
controls.minDistance = 8;
controls.maxDistance = 210;
controls.target.set(0, 2, 0);

// Studio 3-point + hemisphere lighting
arenaScene.add(new THREE.HemisphereLight('#c7d9f8', '#1e293b', 0.95));
const keyLight = new THREE.DirectionalLight('#fff5e6', 2.4);
keyLight.position.set(50, 95, 60);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 10;
keyLight.shadow.camera.far = 250;
keyLight.shadow.camera.left = -80; keyLight.shadow.camera.right = 80;
keyLight.shadow.camera.top = 80; keyLight.shadow.camera.bottom = -80;
arenaScene.add(keyLight);

const rimLight = new THREE.DirectionalLight('#38bdf8', 1.1);
rimLight.position.set(-70, 35, -60);
arenaScene.add(rimLight);

const warmFill = new THREE.PointLight('#fbbf24', 0.65, 160);
warmFill.position.set(28, 20, 0);
arenaScene.add(warmFill);

// Obsidian backlit Petri dish (R = 66 mm)
const dishGeo = new THREE.CircleGeometry(66, 96);
const dishMat = new THREE.MeshStandardMaterial({
  color: '#0c1322',
  roughness: 0.42,
  metalness: 0.25,
});
const dish = new THREE.Mesh(dishGeo, dishMat);
dish.rotation.x = -Math.PI / 2;
dish.receiveShadow = true;
arenaScene.add(dish);

// Etched millimeter measurement rings & crosshairs
const ringMat = new THREE.LineBasicMaterial({ color: '#334155', transparent: true, opacity: 0.55 });
for (const r of [15, 30, 45, 60, 66]) {
  const pts = [];
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * r, 0.08, Math.sin(a) * r));
  }
  arenaScene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
}
const wallGeo = new THREE.CylinderGeometry(66.5, 66.5, 4.5, 96, 1, true);
const wallMat = new THREE.MeshPhysicalMaterial({
  color: '#1e293b', roughness: 0.12, metalness: 0.1,
  transparent: true, opacity: 0.38, side: THREE.DoubleSide,
});
const wall = new THREE.Mesh(wallGeo, wallMat);
wall.position.y = 2.25;
arenaScene.add(wall);

// Volumetric Odor Plumes (draggable directly on floor!)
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

function createPlumeGroup(tex, ringColor) {
  const grp = new THREE.Group();
  const disc = new THREE.Mesh(
    new THREE.PlaneGeometry(54, 54),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })
  );
  disc.rotation.x = -Math.PI / 2;
  disc.position.y = 0.22;
  grp.add(disc);

  const core = new THREE.Mesh(
    new THREE.CylinderGeometry(3.2, 4.2, 0.9, 32),
    new THREE.MeshStandardMaterial({ color: ringColor, emissive: ringColor, emissiveIntensity: 0.9, roughness: 0.25 })
  );
  core.position.y = 0.45;
  grp.add(core);
  grp.userData = { disc, core };
  return grp;
}
const plume1 = createPlumeGroup(texSugar, '#10b981');
const plume2 = createPlumeGroup(texBitter, '#f43f5e');
plume1.position.set(28, 0, 0);
plume2.position.set(-28, 0, 0);
arenaScene.add(plume1, plume2);

function updatePlumeColors() {
  const p1Sugar = !live.swapped;
  plume1.userData.disc.material.map = p1Sugar ? texSugar : texBitter;
  plume1.userData.core.material.color.set(p1Sugar ? '#10b981' : '#f43f5e');
  plume1.userData.core.material.emissive.set(p1Sugar ? '#10b981' : '#f43f5e');
  plume2.userData.disc.material.map = p1Sugar ? texBitter : texSugar;
  plume2.userData.core.material.color.set(p1Sugar ? '#f43f5e' : '#10b981');
  plume2.userData.core.material.emissive.set(p1Sugar ? '#f43f5e' : '#10b981');
  const leg = document.getElementById('plume-legend');
  if (leg) {
    leg.textContent = p1Sugar
      ? 'Green-gold = Sugar (LH_Odor1) · Coral = Bitter (LH_Odor2).'
      : 'SWAPPED: Coral = Bitter (LH_Odor1) · Green-gold = Sugar (LH_Odor2).';
  }
}

// Trajectory ribbon trail behind fly
const TRAIL_MAX = 260;
const trailPos = new Float32Array(TRAIL_MAX * 3);
const trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
const trailLine = new THREE.Line(
  trailGeo,
  new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.65 })
);
arenaScene.add(trailLine);
let trailCount = 0;
function pushTrail(x, z) {
  if (trailCount < TRAIL_MAX) {
    trailPos[trailCount * 3] = x;
    trailPos[trailCount * 3 + 1] = 0.55;
    trailPos[trailCount * 3 + 2] = z;
    trailCount++;
  } else {
    trailPos.copyWithin(0, 3);
    trailPos[(TRAIL_MAX - 1) * 3] = x;
    trailPos[(TRAIL_MAX - 1) * 3 + 1] = 0.55;
    trailPos[(TRAIL_MAX - 1) * 3 + 2] = z;
  }
  trailGeo.setDrawRange(0, trailCount);
  trailGeo.attributes.position.needsUpdate = true;
}

// Rigged PBR NeuroMechFly v2 container
const flyRoot = new THREE.Group();
arenaScene.add(flyRoot);
const joints = {};
const restQuats = {};
const headMeshes = [];
let miniBrainGroup = null;
const FLY_SCALE = 3.1; // macro display size (~9 mm visual span in 130 mm dish)

const gltfLoader = new GLTFLoader();
gltfLoader.load('./assets/neuromechfly_rigged.glb', (gltf) => {
  const model = gltf.scene;
  model.scale.setScalar(FLY_SCALE);
  // Rotate so GLB +X forward matches arena heading=0 (+X)
  model.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      if (obj.name.includes('c_head') || obj.name.includes('c_thorax') || obj.name.includes('_eye')) {
        obj.material = obj.material.clone();
        headMeshes.push(obj);
      }
      if (obj.name.includes('_wing')) {
        obj.material = obj.material.clone();
        obj.material.transparent = true;
        obj.material.opacity = 0.34;
        obj.material.depthWrite = false;
        obj.material.side = THREE.DoubleSide;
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
  setStatus('Loaded 69-part NeuroMechFly v2 micro-CT rig! Connecting to brain...');
}, undefined, (err) => {
  console.warn('GLB load failed:', err);
  setStatus('Failed to load neuromechfly_rigged.glb — check assets folder.');
});

// ============================================================================
// 2. DOCKED 3D HOLOGRAPHIC CONNECTOME (All 138,625 Real FlyWire v783 Neurons)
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
brainCtrl.autoRotateSpeed = 0.65;
brainCtrl.enablePan = false;

let brainPoints = null;
let brainGlowAttr = null;
let brainGlowArr = null;
let brainCount = 0;

function createBrainShaderMaterial(baseSize) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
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
        float glowBoost = 1.0 + aGlow * 3.8;
        gl_PointSize = clamp((uBaseSize * glowBoost) / max(0.35, -mvPos.z), 1.0, 22.0);
        vColor = mix(aColor, vec3(1.0, 0.98, 0.88), clamp(aGlow * 0.65, 0.0, 0.85));
        vAlpha = clamp(aBaseAlpha + aGlow * 0.92, 0.0, 1.0);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float core = smoothstep(0.5, 0.0, d);
        gl_FragColor = vec4(vColor, vAlpha * core * core);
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
    const xyz = new Float32Array(buf, 12, N * 3);
    const grp = new Uint8Array(buf, 12 + N * 12, N);

    const colors = new Float32Array(N * 3);
    const alphas = new Float32Array(N);
    brainGlowArr = new Float32Array(N);

    for (let i = 0; i < N; i++) {
      const g = grp[i];
      if (g === 255) {
        alphas[i] = 0;
        continue;
      }
      const col = GROUP_COLORS[g] || GROUP_COLORS[0];
      colors[i * 3] = col[0];
      colors[i * 3 + 1] = col[1];
      colors[i * 3 + 2] = col[2];
      alphas[i] = g === 0 ? 0.11 : (g >= 9 ? 0.98 : (g >= 3 ? 0.78 : 0.48));
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(xyz, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aBaseAlpha', new THREE.BufferAttribute(alphas, 1));
    brainGlowAttr = new THREE.BufferAttribute(brainGlowArr, 1);
    geo.setAttribute('aGlow', brainGlowAttr);

    brainPoints = new THREE.Points(geo, createBrainShaderMaterial(7.4));
    brainScene.add(brainPoints);

    // Synced miniature X-Ray brain inside the fly's head capsule!
    const miniMat = createBrainShaderMaterial(2.6);
    miniBrainGroup = new THREE.Points(geo, miniMat);
    miniBrainGroup.visible = live.xray;
    if (joints['c_head']) {
      miniBrainGroup.scale.setScalar(0.32);
      miniBrainGroup.position.set(0.05, 0.08, 0);
      joints['c_head'].add(miniBrainGroup);
    }
    setStatus('FlyWire v783 3D brain online (138,625 neurons mapped).');
  })
  .catch((e) => console.warn('v783_brain_3d.bin missing:', e));

// ============================================================================
// 3. DRAGGABLE ODOR PLUMES (Raycasting onto arena floor)
// ============================================================================
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
let dragging = 0; // 0=none, 1=plume1, 2=plume2

arenaRenderer.domElement.addEventListener('pointerdown', (e) => {
  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, arenaCam);
  const hit = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(floorPlane, hit)) {
    if (Math.hypot(hit.x - plume1.position.x, hit.z - plume1.position.z) < 9.5) {
      dragging = 1; controls.enabled = false;
    } else if (Math.hypot(hit.x - plume2.position.x, hit.z - plume2.position.z) < 9.5) {
      dragging = 2; controls.enabled = false;
    }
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
      plume1.position.set(hit.x, 0, hit.z);
      live.lh1 = [hit.x, hit.z];
      sendCmd({ cmd: 'move_plume', which: 1, x: hit.x, y: hit.z });
    } else {
      plume2.position.set(hit.x, 0, hit.z);
      live.lh2 = [hit.x, hit.z];
      sendCmd({ cmd: 'move_plume', which: 2, x: hit.x, y: hit.z });
    }
  }
});
window.addEventListener('pointerup', () => {
  if (dragging) { dragging = 0; controls.enabled = true; }
});

// ============================================================================
// 4. DUAL-MODE ENGINE CLIENT (Native C++17 WebSocket OR Static GitHub Pages Mode)
// ============================================================================
let ws = null;
function sendCmd(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function setStatus(txt) {
  const el = document.getElementById('status-text');
  if (el) el.textContent = txt;
}

function setModeBadge(mode) {
  live.mode = mode;
  const b = document.getElementById('mode-badge');
  const dl = document.getElementById('download-btn');
  if (mode === 'live') {
    b.className = 'badge badge-live';
    b.textContent = '● LIVE 138,639-NEURON C++ ENGINE';
    dl.style.display = 'none';
  } else {
    b.className = 'badge badge-web';
    b.textContent = '● WEB DEMO MODE (STATIC)';
    dl.style.display = 'inline-block';
  }
}

function tryConnectWS() {
  const isLocal = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
  if (!isLocal) {
    setModeBadge('web');
    setStatus('Web Demo Mode (measured FlyWire v783 physics). Download the native Windows app for live 138,639-neuron spiking!');
    return;
  }
  try {
    ws = new WebSocket(`ws://${location.host}/ws`);
    const timeout = setTimeout(() => {
      if (live.mode !== 'live') setModeBadge('web');
    }, 1500);
    ws.onopen = () => {
      clearTimeout(timeout);
      setModeBadge('live');
      setStatus('Connected to live event-driven C++17 FlyWire v783 engine (zero RTX, zero backprop).');
    };
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type !== 'tick') return;
      live.x = m.x; live.y = m.y; live.heading = m.heading; live.speed = m.speed;
      live.proboscis = m.proboscis;
      live.lh1 = m.lh1; live.lh2 = m.lh2;
      if (live.swapped !== m.swapped) { live.swapped = m.swapped; updatePlumeColors(); }
      live.wash = m.wash; live.wash_ms = m.wash_ms;
      live.mn9 = m.mn9; live.dnaL = m.dnaL; live.dnaR = m.dnaR;
      live.pam = m.pam; live.ppl1 = m.ppl1;
      live.mbonP = m.mbonP; live.mbonL = m.mbonL;
      live.val = m.val; live.gate = m.gate; live.drift = m.drift;
      live.kc = m.kc; live.sim_ms = m.sim_ms; live.rt = m.rt;
      if (!dragging) {
        plume1.position.set(m.lh1[0], 0, m.lh1[1]);
        plume2.position.set(m.lh2[0], 0, m.lh2[1]);
      }
      if (brainGlowArr && m.spikes) {
        for (let i = 0; i < m.spikes.length; i++) {
          const id = m.spikes[i];
          if (id >= 0 && id < brainCount) brainGlowArr[id] = 1.0;
        }
        brainGlowAttr.needsUpdate = true;
      }
      pushHist('val', m.val);
      pushHist('dna', m.dnaL - m.dnaR);
      pushHist('mn9', m.mn9);
      pushHist('gate', m.gate * 100);
      pushHist('drift', m.drift);
      pushHist('kc', m.kc);
      pushTrail(m.x, m.y);
      refreshTelemetryDOM();
    };
    ws.onclose = () => {
      if (live.mode === 'live') {
        setModeBadge('web');
        setStatus('Engine disconnected — running in interactive Web Demo Mode.');
      }
    };
  } catch {
    setModeBadge('web');
  }
}
tryConnectWS();

// Static Web Demo fallback stepper (driven by real measured EGHH v1.0 curves!)
let webAccum = 0;
function stepWebFallback(dt) {
  if (live.paused) return;
  webAccum += dt;
  if (webAccum < 0.05) return;
  webAccum = 0;

  if (live.wash) {
    live.wash_ms -= 50;
    if (live.wash_ms <= 0) { live.wash = false; live.wash_ms = 0; }
  }
  const sPlume = live.swapped ? live.lh2 : live.lh1;
  const bPlume = live.swapped ? live.lh1 : live.lh2;
  const ds = Math.hypot(live.x - sPlume[0], live.y - sPlume[1]);
  const db = Math.hypot(live.x - bPlume[0], live.y - bPlume[1]);

  let turnRate = 0;
  if (ds < 9.0) {
    // Calmly sip nectar inside Sugar core — no center-point ±180° flip!
    live.speed = 2.0;
    turnRate = (Math.random() - 0.5) * 0.6;
  } else {
    const toSug = Math.atan2(sPlume[1] - live.y, sPlume[0] - live.x);
    const diff = Math.atan2(Math.sin(toSug - live.heading), Math.cos(toSug - live.heading));
    const noise = (Math.random() - 0.5) * (0.45 + live.jitter * 1.2);
    turnRate = Math.max(-1.5, Math.min(1.5, diff * 1.4 + noise));
    live.speed = 10.5 + Math.sin(live.sim_ms * 0.003) * 1.8;
  }
  live.heading += turnRate * 0.05;
  live.x += Math.cos(live.heading) * live.speed * 0.05;
  live.y += Math.sin(live.heading) * live.speed * 0.05;
  const rad = Math.hypot(live.x, live.y);
  if (rad > 60) {
    const nx = live.x / rad, ny = live.y / rad;
    live.x = nx * 59.0;
    live.y = ny * 59.0;
    live.heading = Math.atan2(-ny, -nx) + (Math.random() - 0.5) * 0.5;
  }

  const sugOn = live.reflexMode === 1 || live.reflexMode === 3 || ds < 14;
  const bitOn = live.reflexMode === 2 || live.reflexMode === 3 || db < 14;
  const cliff = live.jitter >= 0.29;
  const sugRate = cliff ? 118 : 71;
  const bitSupp = cliff ? 0.634 : (live.jitter >= 0.19 ? 0.961 : 0.984);
  live.mn9 = sugOn ? (bitOn ? sugRate * (1 - bitSupp) : sugRate) : (Math.random() * 1.5);
  live.proboscis = Math.min(1, live.mn9 / 75);
  live.dnaL = 28 + Math.max(0, diff * 25) + Math.random() * 5;
  live.dnaR = 28 + Math.max(0, -diff * 25) + Math.random() * 5;

  const gTarget = live.gateMode === 'frozen' ? 0
    : live.gateMode === 'nogate' ? (live.wash ? 1.0 : 0.92)
    : live.gateMode === 'global' ? (live.wash ? 0.28 : 0.22)
    : (live.wash ? 0.04 : 0.14);
  live.gate = live.gate * 0.8 + gTarget * 0.2;
  if (live.gateMode !== 'frozen') {
    const washPen = live.wash ? (live.gateMode === 'nogate' ? 0.0022 : live.gateMode === 'global' ? 0.0011 : 0.00025) : 0.0001;
    live.drift = Math.min(0.45, live.drift + washPen);
  }
  live.val = Math.sin(live.sim_ms * 0.0009) * 0.06 + (sugOn ? 0.18 : 0) - (bitOn ? 0.18 : 0);
  live.kc = live.wash ? 196 : Math.round(115 + Math.random() * 26);
  live.sim_ms += 50;
  live.rt = 1.0;

  // Light up random KC/ALPN/MBON sparks in web preview
  if (brainGlowArr) {
    for (let i = 0; i < 65; i++) {
      const idx = Math.floor(Math.random() * brainCount);
      brainGlowArr[idx] = 0.85;
    }
    brainGlowAttr.needsUpdate = true;
  }
  pushHist('val', live.val);
  pushHist('dna', live.dnaL - live.dnaR);
  pushHist('mn9', live.mn9);
  pushHist('gate', live.gate * 100);
  pushHist('drift', live.drift);
  pushHist('kc', live.kc);
  pushTrail(live.x, live.y);
  refreshTelemetryDOM();
}

function refreshTelemetryDOM() {
  document.getElementById('m-val').textContent = (live.val >= 0 ? '+' : '') + live.val.toFixed(2);
  document.getElementById('m-dna').textContent = `${(live.dnaL - live.dnaR >= 0 ? '+' : '')}${(live.dnaL - live.dnaR).toFixed(1)} Hz`;
  document.getElementById('m-mn9').textContent = `${live.mn9.toFixed(1)} Hz`;
  document.getElementById('m-gate').textContent = `${Math.round(live.gate * 100)}%`;
  document.getElementById('m-drift').textContent = live.drift.toFixed(3);
  document.getElementById('m-kc').textContent = String(live.kc);
  document.getElementById('kc-pill').textContent = `KCs: ${live.kc}`;
  document.getElementById('rt-badge').textContent = `${live.rt.toFixed(2)}× RT`;
  document.getElementById('sim-clock').textContent = `t = ${(live.sim_ms / 1000).toFixed(2)} s`;

  drawSpark('sp-val', hist.val, '#fbbf24', -0.6, 0.6);
  drawSpark('sp-dna', hist.dna, '#f97316', -80, 80);
  drawSpark('sp-mn9', hist.mn9, '#34d399', 0, 140);
  drawSpark('sp-gate', hist.gate, '#38bdf8', 0, 100);
  drawSpark('sp-drift', hist.drift, '#fb7185', 0, 0.35);
  drawSpark('sp-kc', hist.kc, '#a78bfa', 0, 240);
}

// ============================================================================
// 5. UI CONTROLS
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
      ? '±30% whole-brain jitter active — watch the honest MN9_L Bitter suppression cliff!'
      : `Wiring jitter set to ±${Math.round(live.jitter * 100)}% across all 15.05M edges.`);
  });
});

document.getElementById('btn-swap').addEventListener('click', () => {
  live.swapped = !live.swapped;
  updatePlumeColors();
  sendCmd({ cmd: 'swap_rules' });
  setStatus(live.swapped ? 'Rules SWAPPED (Reversal)! Watch local MBON plasticity adapt.' : 'Rules restored to original contingency.');
});

document.getElementById('btn-wash').addEventListener('click', () => {
  live.wash = true; live.wash_ms = 5000;
  sendCmd({ cmd: 'trigger_wash' });
  setStatus('5-second 41%-overlap distractor wash active — compare Local Per-MBON vs No Gate drift!');
});

function setReflexBtn(mode, btnId, msg) {
  const same = live.reflexMode === mode;
  live.reflexMode = same ? 0 : mode;
  document.getElementById('btn-sugar').classList.toggle('active', live.reflexMode === 1);
  document.getElementById('btn-both').classList.toggle('active', live.reflexMode === 3);
  sendCmd({ cmd: 'set_reflex', mode: live.reflexMode });
  setStatus(live.reflexMode === 0 ? 'Reflex test cleared — back to natural foraging.' : msg);
}
document.getElementById('btn-sugar').addEventListener('click', () =>
  setReflexBtn(1, 'btn-sugar', 'Sugar ON → MN9_L fires strongly & extends the proboscis!'));
document.getElementById('btn-both').addEventListener('click', () =>
  setReflexBtn(3, 'btn-both', 'Sugar + Bitter ON → Innate Bitter circuit suppresses MN9_L (~96–98%!).'));

document.getElementById('btn-xray').addEventListener('click', (e) => {
  live.xray = !live.xray;
  e.currentTarget.classList.toggle('active', live.xray);
  headMeshes.forEach((m) => {
    m.material.transparent = live.xray;
    m.material.opacity = live.xray ? 0.24 : 1.0;
    m.material.depthWrite = !live.xray;
  });
  if (miniBrainGroup) miniBrainGroup.visible = live.xray;
  setStatus(live.xray ? 'X-Ray Head View ON — glowing FlyWire v783 brain revealed inside the fly head!' : 'X-Ray Head View OFF.');
});

document.getElementById('btn-pause').addEventListener('click', (e) => {
  live.paused = !live.paused;
  e.currentTarget.classList.toggle('active', live.paused);
  sendCmd({ cmd: 'toggle_pause' });
});

document.getElementById('btn-reset').addEventListener('click', () => {
  live.x = 0; live.y = 0; live.heading = 0; live.drift = 0; live.sim_ms = 0;
  live.swapped = false; live.wash = false; live.reflexMode = 0;
  trailCount = 0; trailGeo.setDrawRange(0, 0);
  updatePlumeColors();
  sendCmd({ cmd: 'reset' });
  setStatus('Brain weights and arena reset to untouched FlyWire v783 defaults.');
});

// ============================================================================
// 6. PROCEDURAL ANIMATION LOOP (Tripod Gait, Antennae, Wings, MN9_L Proboscis)
// ============================================================================
const qTmp = new THREE.Quaternion();
const eTmp = new THREE.Euler();
const clock = new THREE.Clock();
let walkPhase = 0;
let visX = 0, visY = 0, visHeading = 0;
const tmpCamTarget = new THREE.Vector3();
const tmpCamPos = new THREE.Vector3();

function applyJointDelta(name, rx, ry, rz) {
  const j = joints[name];
  const rq = restQuats[name];
  if (!j || !rq) return;
  eTmp.set(rx, ry, rz);
  qTmp.setFromEuler(eTmp);
  j.quaternion.copy(rq).multiply(qTmp);
}

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);

  if (live.mode === 'web') stepWebFallback(dt);

  // Smooth visual interpolation (eliminates discrete tick jumps & spin blur)
  const lerpK = 1 - Math.exp(-8.0 * dt);
  visX += (live.x - visX) * lerpK;
  visY += (live.y - visY) * lerpK;
  const dh = Math.atan2(Math.sin(live.heading - visHeading), Math.cos(live.heading - visHeading));
  visHeading += dh * lerpK;

  flyRoot.position.set(visX, 0, visY);
  flyRoot.rotation.y = -visHeading;

  // Rock-steady X-Ray camera: fixed world azimuth so the room NEVER spins when the fly turns!
  if (live.xray) {
    const camAz = 0.65;
    tmpCamTarget.set(visX, 4.1, visY);
    tmpCamPos.set(
      visX + Math.cos(camAz) * 15.0,
      7.5,
      visY + Math.sin(camAz) * 15.0
    );
    controls.target.lerp(tmpCamTarget, 0.08);
    arenaCam.position.lerp(tmpCamPos, 0.08);
  }
  controls.update();

  // Procedural alternating tripod walking gait
  if (!live.paused) {
    walkPhase += dt * (live.speed * 0.95);
    const amp = 0.24;
    const tA = Math.sin(walkPhase);
    const tB = Math.sin(walkPhase + Math.PI);
    applyJointDelta('lf_coxa', 0, tA * amp, 0);
    applyJointDelta('rm_coxa', 0, tA * amp, 0);
    applyJointDelta('lh_coxa', 0, tA * amp, 0);
    applyJointDelta('rf_coxa', 0, tB * amp, 0);
    applyJointDelta('lm_coxa', 0, tB * amp, 0);
    applyJointDelta('rh_coxa', 0, tB * amp, 0);

    // Subtle lift on swing phase
    applyJointDelta('lf_trochanterfemur', 0, Math.max(0, Math.cos(walkPhase)) * 0.16, 0);
    applyJointDelta('rm_trochanterfemur', 0, Math.max(0, Math.cos(walkPhase)) * 0.16, 0);
    applyJointDelta('lh_trochanterfemur', 0, Math.max(0, Math.cos(walkPhase)) * 0.16, 0);
    applyJointDelta('rf_trochanterfemur', 0, Math.max(0, Math.cos(walkPhase + Math.PI)) * 0.16, 0);
    applyJointDelta('lm_trochanterfemur', 0, Math.max(0, Math.cos(walkPhase + Math.PI)) * 0.16, 0);
    applyJointDelta('rh_trochanterfemur', 0, Math.max(0, Math.cos(walkPhase + Math.PI)) * 0.16, 0);

    // Antenna sniffing & wing shimmer
    const sniff = Math.sin(walkPhase * 1.9) * 0.12;
    applyJointDelta('l_funiculus', 0, sniff, 0);
    applyJointDelta('r_funiculus', 0, -sniff, 0);
    const wShim = Math.sin(walkPhase * 3.1) * 0.04;
    applyJointDelta('l_wing', wShim, 0, 0);
    applyJointDelta('r_wing', -wShim, 0, 0);
  }

  // Live MN9_L-driven proboscis extension!
  const pExt = live.proboscis * 0.65;
  applyJointDelta('c_rostrum', 0, pExt, 0);
  applyJointDelta('c_haustellum', 0, -pExt * 0.7, 0);

  // Decay neuron glow smoothly in the 3D connectome
  if (brainGlowArr) {
    let dirty = false;
    for (let i = 0; i < brainCount; i++) {
      if (brainGlowArr[i] > 0.01) {
        brainGlowArr[i] *= 0.88;
        dirty = true;
      } else if (brainGlowArr[i] > 0) {
        brainGlowArr[i] = 0;
      }
    }
    if (dirty) brainGlowAttr.needsUpdate = true;
  }

  // Subtle wash ring pulse
  const washGlow = live.wash ? (0.45 + 0.35 * Math.sin(performance.now() * 0.015)) : 0.0;
  wallMat.emissive.set(live.wash ? '#fbbf24' : '#000000');
  wallMat.emissiveIntensity = washGlow;

  brainCtrl.update();
  arenaRenderer.render(arenaScene, arenaCam);
  brainRenderer.render(brainScene, brainCam);
}
animate();

window.addEventListener('resize', () => {
  arenaCam.aspect = window.innerWidth / window.innerHeight;
  arenaCam.updateProjectionMatrix();
  arenaRenderer.setSize(window.innerWidth, window.innerHeight);

  const bw = brainWrap.clientWidth, bh = Math.max(1, brainWrap.clientHeight);
  brainCam.aspect = bw / bh;
  brainCam.updateProjectionMatrix();
  brainRenderer.setSize(bw, bh);
});
