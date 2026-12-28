// test_browser_engine_v3.mjs — Node.js parity gate for FLYSUB02 (v3.0 unified Arc 3A + Arc 3B)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SubConnectome, EventDrivenSubBrain } from '../web/src/brainEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BIN_PATH = path.resolve(__dirname, '../assets/v783_subconnectome_v3.bin');

const raw = fs.readFileSync(BIN_PATH);
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const conn = SubConnectome.fromArrayBuffer(ab);
const G = conn.groups;

console.log('=== Node.js Browser Engine v3.0 Parity Gate (FLYSUB02) ===');
console.log(`Loaded format=${conn.format} | N=${conn.nNeurons} | E_static=${conn.nStaticEdges} | E_plastic=${conn.nPlasticEdges}`);
console.log('Lobe counts:', conn.plasticLobeCounts, '| cxReady:', conn.cxReady);

function cosBump(col, centerDeg, peakHz, baseHz = 2.0) {
  const rad = ((col * 45 - centerDeg) * Math.PI) / 180;
  return baseHz + (peakHz - baseHz) * Math.pow(0.5 * (1 + Math.cos(rad)), 2);
}

function runProbe(entries, durMs = 1000, resetBrain = true) {
  const brain = new EventDrivenSubBrain(conn);
  if (resetBrain) brain.resetAll();
  const idx = new Int32Array(2048);
  const rate = new Float32Array(2048);
  let len = 0;
  for (const [arr, hz] of entries) {
    if (!arr || hz <= 0) continue;
    for (let i = 0; i < arr.length && len < idx.length; i++) {
      idx[len] = arr[i]; rate[len] = hz; len++;
    }
  }
  const steps = Math.round(durMs / brain.dt);
  const t0 = performance.now();
  for (let s = 0; s < steps; s++) brain.step(idx, rate, len, false, false);
  const wallS = (performance.now() - t0) / 1000;
  const winS = durMs / 1000;
  const cx = brain.decodeCompass(winS);
  return {
    wallS, rt: winS / wallS,
    mn9: brain.cntMn9 / winS,
    dnaLR: (brain.cntDna02L - brain.cntDna02R) / winS,
    cx,
  };
}

// G1 & G2: Sugar / Bitter reflex parity
const rSug = runProbe([[G.sugar_grn, 200]], 1000);
const rBit = runProbe([[G.sugar_grn, 200], [G.bitter_grn, 200]], 1000);
const rLh1 = runProbe([[G.lh1_l, 150], [G.lh1_r, 30]], 1000);
console.log(`  G1 Sugar 200Hz        : MN9=${rSug.mn9.toFixed(1)} Hz (${rSug.rt.toFixed(2)}x RT)`);
console.log(`  G2 Sugar+Bitter       : MN9=${rBit.mn9.toFixed(1)} Hz`);
console.log(`  G3 LH1 150L/30R       : DNa02 L-R=${rLh1.dnaLR >= 0 ? '+' : ''}${rLh1.dnaLR.toFixed(1)} Hz`);

// G5: Arc 3A Compass sweep (8 EPG heading angles vs fixed FC2 goal col 0 = 0°)
const angles = [0, 45, 90, 135, 180, -135, -90, -45];
const sweep = [];
for (const ang of angles) {
  const ents = [];
  for (let c = 0; c < 8; c++) {
    ents.push([G[`epg_c${c}`], cosBump(c, ang, 140, 2)]);
    ents.push([G[`fc2ab_c${c}`], cosBump(c, 0, 140, 2)]);
  }
  const r = runProbe(ents, 600);
  sweep.push({ ang, dnaLR: r.dnaLR, epgDeg: r.cx.epgDeg, fc2Deg: r.cx.fc2Deg });
}
const y = sweep.map((s) => s.dnaLR);
const meanY = y.reduce((a, b) => a + b, 0) / y.length;
const th = sweep.map((s) => (s.ang * Math.PI) / 180);
// Least-squares fit a + b sin(th) + c cos(th)
const S = th.map(Math.sin), C = th.map(Math.cos);
const bHat = S.reduce((a, s, i) => a + s * (y[i] - meanY), 0) / S.reduce((a, s) => a + s * s, 0);
const cHat = C.reduce((a, c, i) => a + c * (y[i] - meanY), 0) / C.reduce((a, c) => a + c * c, 0);
const ssRes = y.reduce((a, yi, i) => a + Math.pow(yi - (meanY + bHat * S[i] + cHat * C[i]), 2), 0);
const ssTot = y.reduce((a, yi) => a + Math.pow(yi - meanY, 2), 0);
const r2 = 1 - ssRes / Math.max(1e-9, ssTot);
const peak = Math.max(...y.map(Math.abs));
console.log(`  G5 CX Compass 8-angle : peak=${peak.toFixed(1)} Hz | R2=${r2.toFixed(3)} | vals=${y.map((v) => v.toFixed(0)).join(',')}`);

// G6: Arc 3A FB1H live pause/burst (Odor_A + Sugar vs Odor_A + Bitter, ZERO direct FB1H Poisson!)
const odorA = [...G.odor_a_l, ...G.odor_a_r];
const rFbO = runProbe([[odorA, 150]], 800);
const rFbS = runProbe([[odorA, 150], [G.sugar_grn, 100], [G.pam_dan, 150]], 800);
const rFbB = runProbe([[odorA, 150], [G.bitter_grn, 100], [G.ppl1_dan, 150]], 800);
console.log(`  G6 FB1H Odor/Sug/Bit  : Odor=${rFbO.cx.fb1hHz.toFixed(1)} | Sugar=${rFbS.cx.fb1hHz.toFixed(1)} | Bitter=${rFbB.cx.fb1hHz.toFixed(1)} Hz`);

// G7: Arc 3B DPM + MBON11 live firing & lobe tagging
console.log(`  G7 DPM / MBON11 OdorA : DPM=${rFbO.cx.dpmHz.toFixed(1)} Hz | MBON11=${rFbO.cx.mbon11Hz.toFixed(1)} Hz | lobes=${JSON.stringify(conn.plasticLobeCounts)}`);

const checks = [
  ['G1 Sugar MN9>=80 Hz', rSug.mn9 >= 80],
  ['G2 Bitter supp>=90%', rBit.mn9 <= rSug.mn9 * 0.1],
  ['G3 LH1 DNa02>=+30 Hz', rLh1.dnaLR >= 30],
  ['G5 CX Compass R2>=0.70 & peak>=20', r2 >= 0.7 && peak >= 20],
  ['G6 FB1H Bitter > Sugar', rFbB.cx.fb1hHz > rFbS.cx.fb1hHz + 5],
  ['G7 DPM & MBON11 live (>10 Hz)', rFbO.cx.dpmHz > 10 && rFbO.cx.mbon11Hz > 10],
];
console.log('\n=== v3.0 GATE SUMMARY ===');
let allOk = true;
for (const [nm, ok] of checks) {
  console.log(`  ${nm.padEnd(36)}: ${ok ? 'PASS' : 'FAIL'}`);
  if (!ok) allOk = false;
}
process.exit(allOk ? 0 : 1);
