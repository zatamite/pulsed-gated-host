import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const $ = (id) => document.getElementById(id);
const CATEGORIES = ['All', 'Escape', 'Courtship', 'Walking', 'Grooming', 'Feeding', 'Steering', 'Sensory/MB'];
const DISPLAY_METERS = [
  { key: 'vPR6', label: 'vPR6 Song', max: 25, cls: 'c-teal' },
  { key: 'dPR1', label: 'dPR1 Song', max: 350, cls: 'c-teal' },
  { key: 'GF', label: 'GF Jump', max: 450, cls: 'c-rose' },
  { key: 'TTMn', label: 'TTMn Jump', max: 90, cls: 'c-rose' },
  { key: 'MN9', label: 'MN9 Feeding', max: 140, cls: 'c-amber' },
  { key: 'walk_stance_hz', label: 'Walk Stance', max: 16, cls: 'c-emerald' },
  { key: 'MDN', label: 'MDN Backwalk', max: 120, cls: 'c-violet' },
  { key: 'T1_groom_ratio', label: 'T1 Groom×', max: 16, cls: 'c-cyan' },
  { key: 'wing_steering_MNs', label: 'Wing Steer', max: 80, cls: 'c-cyan' },
  { key: 'DNa02_RL', label: 'DNa02 R−L', max: 60, cls: 'c-amber', signed: true },
];

let bundle = null;
let nodeById = {};
let activeCat = 'All';
let searchText = '';
let probeA = null;
let probeB = null;
let activeShowcase = null;
let stimulating = true;
let audioOn = false;
let audioCtx = null;

// Three.js
let renderer, scene, camera, controls;
let flyRoot, probeTip, probeBeam, probeRing, loomDisc;
let joints = {}, restQuats = {};
let animT = 0, lastTs = performance.now();

function getRate(node, key) {
  if (!node || !bundle) return 0;
  const idx = bundle.core_keys.indexOf(key);
  return idx >= 0 ? Number(node.m[idx] || 0) : 0;
}

function getEffectiveRates() {
  const out = {};
  for (const k of (bundle ? bundle.core_keys : [])) out[k] = 0;
  if (!stimulating || !probeA) return out;
  for (const k of bundle.core_keys) out[k] = getRate(probeA, k);
  // If a verified 30x30 pair exists for A+B, overwrite with exact A100 pair measurement!
  const pairRec = getPairRecord(probeA, probeB);
  if (pairRec) {
    bundle.pair_keys.forEach((pk, i) => { out[pk] = pairRec[i][0]; });
  } else if (probeB) {
    // Otherwise average? Never fabricate synergy — keep Probe A primary + note B separately
  }
  return out;
}

function getPairKey(a, b) {
  if (!a || !b || !bundle) return null;
  const ka = a.id.replace('MOD::', '').replace('DN::', '');
  const kb = b.id.replace('MOD::', '').replace('DN::', '');
  if (bundle.pairs[`${ka}+${kb}`]) return `${ka}+${kb}`;
  if (bundle.pairs[`${kb}+${ka}`]) return `${kb}+${ka}`;
  return null;
}
function getPairRecord(a, b) {
  const k = getPairKey(a, b);
  return k ? bundle.pairs[k] : null;
}

function initThree() {
  const wrap = $('fly-3d-wrap');
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(wrap.clientWidth || 640, wrap.clientHeight || 480);
  renderer.shadowMap.enabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  wrap.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x060b16);
  scene.fog = new THREE.Fog(0x060b16, 16, 36);

  camera = new THREE.PerspectiveCamera(36, (wrap.clientWidth || 640) / (wrap.clientHeight || 480), 0.1, 100);
  camera.position.set(4.5, 3.1, 4.7);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0.9, 0);
  controls.minDistance = 2.0;
  controls.maxDistance = 16;

  // Lighting
  scene.add(new THREE.HemisphereLight(0xc7d2fe, 0x0f172a, 1.35));
  const key = new THREE.DirectionalLight(0xffffff, 2.0);
  key.position.set(5, 8, 5);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xa78bfa, 0.95);
  rim.position.set(-5, 3, -5);
  scene.add(rim);

  // Arena grid floor
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(14, 64),
    new THREE.MeshStandardMaterial({ color: 0x0b1224, roughness: 0.85, metalness: 0.1 })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(16, 20, 0x312e81, 0x1e293b);
  grid.position.y = 0.005;
  scene.add(grid);

  flyRoot = new THREE.Group();
  scene.add(flyRoot);

  // Glowing micro-electrode probe hovering over brain/thorax
  const probeGroup = new THREE.Group();
  const shaft = new THREE.Mesh(
    new THREE.CylinderGeometry(0.015, 0.032, 2.6, 12),
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.8, roughness: 0.25 })
  );
  shaft.position.set(0, 1.3, 0);
  probeGroup.add(shaft);
  probeTip = new THREE.Mesh(
    new THREE.SphereGeometry(0.09, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xa78bfa })
  );
  probeGroup.add(probeTip);
  probeBeam = new THREE.Mesh(
    new THREE.ConeGeometry(0.32, 1.0, 20, 1, true),
    new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false })
  );
  probeBeam.position.set(0, -0.45, 0);
  probeGroup.add(probeBeam);
  probeGroup.position.set(1.15, 2.05, 0.0);
  probeGroup.rotation.z = 0.30;
  flyRoot.add(probeGroup);

  probeRing = new THREE.Mesh(
    new THREE.RingGeometry(1.1, 1.3, 48),
    new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.25, side: THREE.DoubleSide })
  );
  probeRing.rotation.x = -Math.PI / 2;
  probeRing.position.y = 0.02;
  scene.add(probeRing);

  // Loom disc for escape/courtship abort visual
  loomDisc = new THREE.Mesh(
    new THREE.CircleGeometry(1.5, 40),
    new THREE.MeshBasicMaterial({ color: 0xfb7185, transparent: true, opacity: 0.0, side: THREE.DoubleSide })
  );
  loomDisc.position.set(3.4, 2.6, 0);
  loomDisc.lookAt(0, 1.0, 0);
  scene.add(loomDisc);

  // Load realistic NeuroMechFly PBR male model
  new GLTFLoader().load('./assets/neuromechfly_rigged.glb', (gltf) => {
    const model = gltf.scene;
    model.position.set(0, 0.05, 0);
    model.scale.setScalar(1.08);
    model.traverse((obj) => {
      if (obj.name) {
        joints[obj.name] = obj;
        restQuats[obj.name] = obj.quaternion.clone();
      }
      if (obj.isMesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        const nm = obj.name || '';
        obj.material = obj.material.clone();
        if (nm.includes('_eye')) {
          obj.material.color.setHex(0xb91c1c);
          obj.material.emissive.setHex(0x450a0a);
          obj.material.emissiveIntensity = 0.28;
          obj.material.roughness = 0.16;
        } else if (nm.includes('abdomen5') || nm.includes('abdomen6')) {
          obj.material.color.setHex(0x1b1410);
          obj.material.roughness = 0.36;
        } else if (nm.includes('_wing')) {
          obj.material.color.setHex(0xe0f2fe);
          obj.material.transparent = true;
          obj.material.opacity = 0.34;
          obj.material.depthWrite = false;
          obj.material.side = THREE.DoubleSide;
        } else if (nm.includes('head') || nm.includes('thorax') || nm.includes('abdomen')) {
          obj.material.color.setHex(0xa86f32);
          obj.material.roughness = 0.34;
        } else {
          obj.material.color.setHex(0x7c4e24);
          obj.material.roughness = 0.44;
        }
      }
    });
    flyRoot.add(model);
  });

  window.addEventListener('resize', () => {
    const w = wrap.clientWidth || 640;
    const h = wrap.clientHeight || 480;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });
}

function setCamPreset(name) {
  if (name === 'iso') { camera.position.set(4.5, 3.1, 4.7); controls.target.set(0, 0.9, 0); }
  else if (name === 'side') { camera.position.set(0, 1.35, 6.2); controls.target.set(0, 0.9, 0); }
  else if (name === 'top') { camera.position.set(0.01, 7.2, 0.1); controls.target.set(0, 0.8, 0); }
}

function setJointRot(name, rx, ry, rz) {
  const j = joints[name];
  const q0 = restQuats[name];
  if (!j || !q0) return;
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz));
  j.quaternion.copy(q0).multiply(q);
}

function playBeep(freq, dur = 0.08, vol = 0.04) {
  if (!audioOn) return;
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = freq > 220 ? 'triangle' : 'sine';
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(vol, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + dur);
  osc.connect(gain).connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + dur);
}

function renderShowcases() {
  const box = $('showcase-list');
  box.innerHTML = '';
  for (const sc of bundle.showcases) {
    const btn = document.createElement('button');
    btn.className = 'ctrl-btn' + (activeShowcase && activeShowcase.id === sc.id ? ' active' : '');
    btn.innerHTML = `<span>${sc.title}</span><span class="sc-tag">${sc.badge}</span>`;
    btn.addEventListener('click', () => {
      activeShowcase = sc;
      probeA = nodeById[sc.probe_a] || null;
      probeB = nodeById[sc.probe_b] || null;
      stimulating = true;
      $('btn-stim').classList.add('active');
      playBeep(sc.mode === 'courtship_loom' ? 280 : 180, 0.12);
      renderAll();
    });
    box.appendChild(btn);
  }
}

function renderCategories() {
  const row = $('cat-chips');
  row.innerHTML = '';
  for (const cat of CATEGORIES) {
    const c = document.createElement('button');
    c.className = 'chip' + (activeCat === cat ? ' active' : '');
    c.textContent = cat;
    c.addEventListener('click', () => { activeCat = cat; renderCategories(); renderNodeList(); });
    row.appendChild(c);
  }
}

function renderNodeList() {
  const list = $('node-list');
  list.innerHTML = '';
  const q = searchText.trim().toLowerCase();
  const filtered = bundle.nodes.filter((n) => {
    if (activeCat !== 'All' && n.cat !== activeCat) return false;
    if (q && !n.lbl.toLowerCase().includes(q) && !n.id.toLowerCase().includes(q) && !n.cat.toLowerCase().includes(q)) return false;
    return true;
  });
  for (const n of filtered.slice(0, 140)) {
    const row = document.createElement('div');
    const isA = probeA && probeA.id === n.id;
    const isB = probeB && probeB.id === n.id;
    row.className = 'node-item' + (isA ? ' sel-a' : '') + (isB ? ' sel-b' : '');
    row.innerHTML = `<span>${n.lbl}</span><span class="node-meta"><span class="node-cat">${n.cat}</span><button class="btn-b" title="Assign as Probe B">+B</button></span>`;
    row.addEventListener('click', (ev) => {
      if (ev.target.classList.contains('btn-b') || ev.shiftKey) {
        probeB = n;
      } else {
        probeA = n;
        activeShowcase = null;
      }
      stimulating = true;
      $('btn-stim').classList.add('active');
      playBeep(220 + Math.min(260, getRate(n, 'pop_hz') * 20), 0.06);
      renderAll();
    });
    list.appendChild(row);
  }
}

function renderTelemetry() {
  $('slot-a-name').textContent = probeA ? probeA.lbl : '—';
  $('slot-b-name').textContent = probeB ? probeB.lbl : 'Optional (30×30 pair)';
  $('probe-pill').textContent = probeA
    ? `${stimulating ? '⚡ STIM' : 'PAUSED'}: ${probeA.lbl}${probeB ? ' + ' + probeB.lbl : ''}`
    : 'No electrode active';

  const rates = getEffectiveRates();
  const badge = $('beh-badge');
  badge.className = 'beh-badge';
  if (!stimulating || !probeA) {
    badge.textContent = 'IDLE • RESTING FLY';
  } else if (rates.GF >= 60) {
    badge.textContent = `ESCAPE • GF ${rates.GF.toFixed(0)} Hz`;
    badge.classList.add('b-esc');
  } else if (rates.vPR6 >= 1.5 || rates.dPR1 >= 40) {
    badge.textContent = `COURTSHIP • vPR6 ${rates.vPR6.toFixed(1)} Hz`;
    badge.classList.add('b-song');
  } else if (rates.MN9 >= 40) {
    badge.textContent = `FEEDING • MN9 ${rates.MN9.toFixed(0)} Hz`;
    badge.classList.add('b-active');
  } else if (rates.T1_groom_ratio >= 2.5) {
    badge.textContent = `GROOMING • T1 ${rates.T1_groom_ratio.toFixed(1)}×`;
    badge.classList.add('b-active');
  } else if (rates.walk_stance_hz >= 4.0) {
    badge.textContent = `WALKING • ${rates.walk_stance_hz.toFixed(1)} Hz`;
    badge.classList.add('b-active');
  } else {
    badge.textContent = `ACTIVE • pop ${rates.pop_hz.toFixed(2)} Hz`;
    badge.classList.add('b-active');
  }

  // KPIs
  const kpi = $('kpi-grid');
  if (!probeA) {
    kpi.innerHTML = '<div class="kpi"><span>Status</span><strong>Ready</strong><small>533 A100 nodes loaded</small></div><div class="kpi"><span>Pairs</span><strong>435</strong><small>30×30 nonlinear matrix</small></div>';
  } else {
    const pTxt = probeA.bp < 0.001 ? probeA.bp.toExponential(1) : probeA.bp.toFixed(3);
    kpi.innerHTML = `
      <div class="kpi"><span>Strongest Effect</span><strong>${probeA.bm.replace('_hz','')}</strong><small>p = ${pTxt}</small></div>
      <div class="kpi"><span>Cohen's d</span><strong>${probeA.bd >= 0 ? '+' : ''}${probeA.bd.toFixed(2)}</strong><small>n = ${probeA.n} reps</small></div>
      <div class="kpi"><span>Pop Rate</span><strong>${rates.pop_hz.toFixed(2)} Hz</strong><small>${probeA.cat}</small></div>
      <div class="kpi"><span>Node ID</span><strong>${probeA.lbl.slice(0, 12)}</strong><small>${stimulating ? 'Stim ON' : 'Stim OFF'}</small></div>`;
  }

  // 10 live meters
  const ml = $('meter-list');
  ml.innerHTML = '';
  for (const m of DISPLAY_METERS) {
    const v = Number(rates[m.key] || 0);
    const pct = m.signed ? Math.min(100, Math.abs(v) / m.max * 100) : Math.min(100, Math.max(0, v) / m.max * 100);
    const row = document.createElement('div');
    row.className = 'meter-row';
    row.innerHTML = `<span>${m.label}</span><div class="m-bar"><i class="${m.cls}" style="width:${pct.toFixed(1)}%"></i></div><strong>${v.toFixed(1)}</strong>`;
    ml.appendChild(row);
  }

  // Pairwise Synergy card
  const synEl = $('synergy-body');
  const pk = getPairKey(probeA, probeB);
  const prec = pk ? bundle.pairs[pk] : null;
  if (prec) {
    const items = bundle.pair_keys.map((k, i) => ({ k, val: prec[i][0], syn: prec[i][1] }))
      .sort((x, y) => Math.abs(y.syn) - Math.abs(x.syn)).slice(0, 5);
    synEl.innerHTML = `<div style="margin-bottom:4px;color:#bae6fd;font-weight:700">${pk} (A100 n=4)</div>` +
      items.map((it) => `<div class="syn-row"><span>${it.k}</span><span>${it.val.toFixed(1)} <span class="${it.syn >= 0 ? 'syn-pos' : 'syn-neg'}">(${it.syn >= 0 ? '+' : ''}${it.syn.toFixed(1)})</span></span></div>`).join('');
  } else if (probeA && probeB) {
    synEl.innerHTML = `Pair <code>${probeA.lbl} + ${probeB.lbl}</code> is outside the canonical <code>30×30</code> matrix. Try any two <strong>★</strong> modules (e.g. <code>LPLC2 + LB3bc_sugar</code>, <code>LPLC2 + GF</code>).`;
  } else {
    synEl.innerHTML = `Select two modules from the canonical <code>30×30</code> set (e.g. <code>LPLC2 + LB3bc_sugar</code>) to inspect real nonlinear synergy or conflict.`;
  }

  // Showcase Benchmark card + canvas bar chart
  const canvas = $('sc-canvas');
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (activeShowcase) {
    $('sc-summary').textContent = activeShowcase.summary;
    $('sc-src').textContent = `Source: ${activeShowcase.source}`;
    const bars = activeShowcase.bars;
    const maxV = Math.max(1, ...bars.map((b) => Math.abs(b[1])));
    const pad = 10, bw = (canvas.width - pad * 2) / bars.length - 6;
    ctx.textAlign = 'center';
    bars.forEach(([lbl, val], i) => {
      const x = pad + i * (bw + 6);
      const cx = x + bw / 2;
      const h = Math.max(3, (Math.abs(val) / maxV) * 72);
      const y = 94 - h;
      ctx.fillStyle = val < 0 ? '#fb7185' : (i === bars.length - 1 ? '#2dd4bf' : '#a78bfa');
      ctx.fillRect(x, y, bw, h);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = 'bold 8.5px Consolas, monospace';
      ctx.fillText(String(val), cx, y - 4);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '8px Segoe UI, sans-serif';
      ctx.fillText(lbl, cx, 110, bw + 5);
    });
    ctx.textAlign = 'left';
  } else {
    $('sc-summary').textContent = 'Pick a Volume 4 showcase on the left or probe any of the 533 verified MaleCNS A100 conditions.';
    $('sc-src').textContent = 'Atlas: exp_v4_00_h100_471dn_atlas.json (n=8/node)';
    ctx.fillStyle = '#64748b';
    ctx.font = '10px Segoe UI, sans-serif';
    ctx.fillText('Click a Showcase Experiment to plot results', 38, 64);
  }
}

function renderAll() {
  renderShowcases();
  renderNodeList();
  renderTelemetry();
}

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTs) * 0.001);
  lastTs = now;
  animT += dt;

  const r = getEffectiveRates();
  const active = stimulating && probeA;

  // Color & pulse electrode
  const isEsc = active && r.GF >= 60;
  const isSong = active && (r.vPR6 >= 1.5 || r.dPR1 >= 40);
  const col = !active ? 0x64748b : isEsc ? 0xfb7185 : isSong ? 0x2dd4bf : 0xa78bfa;
  if (probeTip) probeTip.material.color.setHex(col);
  if (probeBeam) {
    probeBeam.material.color.setHex(col);
    probeBeam.material.opacity = active ? 0.16 + 0.10 * Math.sin(animT * 10) : 0.03;
  }
  if (probeRing) {
    probeRing.material.color.setHex(col);
    const sc = active ? 1.0 + 0.08 * Math.sin(animT * 6) : 0.85;
    probeRing.scale.set(sc, sc, 1);
  }

  // Loom disc pulse for predator loom showcases
  const showLoom = active && ((activeShowcase && activeShowcase.mode === 'courtship_loom' && (animT % 4.0) > 2.0) || (activeShowcase && activeShowcase.mode === 'loom_feed_abort') || isEsc);
  if (loomDisc) {
    loomDisc.material.opacity = showLoom ? 0.25 + 0.2 * Math.abs(Math.sin(animT * 4)) : 0.0;
    const ls = showLoom ? 0.6 + 0.4 * ((animT * 0.7) % 1) : 0.2;
    loomDisc.scale.set(ls, ls, 1);
  }

  // Procedural 3D fly kinematics driven proportionally by exact A100 rates
  if (flyRoot) {
    const walkAmp = active ? Math.min(1.0, r.walk_stance_hz / 10.0) : 0.0;
    const jumpPulse = isEsc ? Math.max(0, Math.sin(animT * 6)) : 0.0;
    const yawTurn = active ? THREE.MathUtils.clamp(r.DNa02_RL / 50.0, -0.5, 0.5) : 0.0;
    flyRoot.position.y = jumpPulse * 0.55 + Math.sin(animT * 2.5) * 0.015;
    flyRoot.rotation.y = yawTurn * 0.35 + (active && r.MDN > 40 ? Math.sin(animT * 4) * 0.05 : 0);

    // Wing extension + vibration during courtship song (silenced during loom abort!)
    const wingSong = isSong && !showLoom;
    const lWingAng = wingSong ? 0.95 + 0.12 * Math.sin(animT * 52) : (active ? 0.08 * Math.sin(animT * 4) : 0);
    setJointRot('l_wing', 0, lWingAng, wingSong ? 0.18 : 0);
    setJointRot('r_wing', 0, isEsc ? -0.45 * jumpPulse : 0, 0);

    // Head dip for feeding (MN9)
    const feedDip = active ? Math.min(1.0, r.MN9 / 110.0) : 0;
    setJointRot('c_head', 0, 0, -feedDip * 0.38 - 0.05 * Math.sin(animT * 6) * feedDip);

    // Tripod legs walking stride / front-leg eye grooming
    const groom = active ? Math.min(1.0, Math.max(0, (r.T1_groom_ratio - 1.2) / 8.0)) : 0;
    const legNames = ['lf', 'lm', 'lh', 'rf', 'rm', 'rh'];
    const phases = [0, Math.PI, 0, Math.PI, 0, Math.PI];
    legNames.forEach((lg, i) => {
      const s = Math.sin(animT * 10 + phases[i]) * walkAmp * 0.28;
      if (lg === 'lf' && groom > 0.15) {
        setJointRot('lf_coxa', -0.4 * groom, 0.3 * groom, -0.8 * groom + 0.22 * Math.sin(animT * 16));
      } else {
        setJointRot(`${lg}_coxa`, 0, s, jumpPulse * -0.25);
      }
      setJointRot(`${lg}_femur`, 0, 0, -Math.abs(s) * 0.35 + jumpPulse * 0.35);
    });
  }

  controls.update();
  renderer.render(scene, camera);
}

async function boot() {
  initThree();
  const res = await fetch('./assets/v4_atlas_probe_v9.json');
  bundle = await res.json();
  bundle.nodes.forEach((n) => { nodeById[n.id] = n; });

  $('mode-badge').textContent = `A100 LIVE (${bundle.n_conditions})`;
  $('mode-badge').className = 'badge badge-live';

  // Wire controls
  $('node-search').addEventListener('input', (e) => { searchText = e.target.value; renderNodeList(); });
  $('btn-stim').addEventListener('click', () => {
    stimulating = !stimulating;
    $('btn-stim').classList.toggle('active', stimulating);
    renderTelemetry();
  });
  $('btn-clear-b').addEventListener('click', () => { probeB = null; renderAll(); });
  $('btn-reset').addEventListener('click', () => { probeA = null; probeB = null; activeShowcase = null; stimulating = false; $('btn-stim').classList.remove('active'); renderAll(); });
  $('btn-audio').addEventListener('click', () => { audioOn = !audioOn; $('btn-audio').textContent = audioOn ? '🔊' : '🔇'; if (audioOn) playBeep(320, 0.08); });
  $('cam-row').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      $('cam-row').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      setCamPreset(b.dataset.cam);
    });
  });

  renderCategories();
  // Default launch showcase: Courtship Song + 10 ms Loom Abort!
  activeShowcase = bundle.showcases[0];
  probeA = nodeById[activeShowcase.probe_a] || bundle.nodes[0];
  probeB = nodeById[activeShowcase.probe_b] || null;
  renderAll();
  requestAnimationFrame(animate);
}

boot().catch((err) => {
  console.error('Probe v9.0 boot failed:', err);
  $('mode-badge').textContent = 'LOAD ERROR';
});
