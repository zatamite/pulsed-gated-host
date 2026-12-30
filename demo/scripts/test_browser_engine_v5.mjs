// test_browser_engine_v5.mjs — Node.js parity gate for v783_subconnectome_v5.bin (Arcs 1–7 GO circuits)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SubConnectome, EventDrivenSubBrain } from '../web/src/brainEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BIN_PATH = path.resolve(__dirname, '../assets/v783_subconnectome_v5.bin');

const raw = fs.readFileSync(BIN_PATH);
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const conn = SubConnectome.fromArrayBuffer(ab);
const G = conn.groups;

console.log('=== Node.js Browser Engine v5.0 Parity Gate (Arcs 1–7 GO Circuits) ===');
console.log(`Loaded N=${conn.nNeurons} | E_st=${conn.nStaticEdges} | E_pl=${conn.nPlasticEdges} | E_cx=${conn.nCxPlasticEdges}`);

function packPoi(entries) {
  const idx = new Int32Array(2048);
  const rate = new Float32Array(2048);
  let len = 0;
  for (const [arr, hz] of entries) {
    if (!arr || hz <= 0) continue;
    for (let i = 0; i < arr.length && len < idx.length; i++) {
      idx[len] = arr[i]; rate[len] = hz; len++;
    }
  }
  return { idx, rate, len };
}

function runProbe(entries, durMs = 800) {
  const b = new EventDrivenSubBrain(conn);
  b.resetAll();
  const { idx, rate, len } = packPoi(entries);
  const steps = Math.round(durMs / b.dt);
  for (let s = 0; s < steps; s++) b.step(idx, rate, len, false, false);
  const w = durMs / 1000;
  return {
    mn9L: b.cntMn9 / w,
    mn9R: b.cntMn9R / (w * Math.max(1, G.mn9_r.length)),
    fdg: b.cntFdg / (w * Math.max(1, G.fdg.length)),
    dnp01: b.cntDnp01 / (w * Math.max(1, G.dnp01_l.length)),
    dnp04: b.cntDnp04 / (w * Math.max(1, G.dnp04_l.length)),
    adn1: b.cntAdn1 / (w * Math.max(1, G.adn1.length)),
    adn2: b.cntAdn2 / (w * Math.max(1, G.adn2.length)),
    dng11: b.cntDng11 / (w * Math.max(1, G.dng11.length)),
    dng12: b.cntDng12 / (w * Math.max(1, G.dng12_all.length)),
  };
}

const rSug = runProbe([[G.sugar_grn, 150]]);
const rBit = runProbe([[G.sugar_grn, 150], [G.bitter_grn, 200]]);
const rLoomFeed = runProbe([[G.sugar_grn, 150], [G.lplc2_l, 150], [G.lc4_l, 150]]);
const rEye = runProbe([[G.bm_eye_top, 120]]);
const rAnt = runProbe([[G.jo_groom_top, 120]]);
const rEyeLoom = runProbe([[G.bm_eye_top, 120], [G.lplc2_l, 150], [G.lc4_l, 150]]);

console.log(`  Sugar 150Hz      : MN9_L=${rSug.mn9L.toFixed(1)} MN9_R=${rSug.mn9R.toFixed(1)} Fdg=${rSug.fdg.toFixed(1)} Hz`);
console.log(`  Sugar+Bitter 200 : MN9_L=${rBit.mn9L.toFixed(1)} MN9_R=${rBit.mn9R.toFixed(1)} Hz (supp=${((1 - rBit.mn9L / Math.max(1e-6, rSug.mn9L)) * 100).toFixed(1)}%)`);
console.log(`  Sugar+Loom 150   : MN9_L=${rLoomFeed.mn9L.toFixed(1)} Hz (supp=${((1 - rLoomFeed.mn9L / Math.max(1e-6, rSug.mn9L)) * 100).toFixed(1)}%) | DNp01=${rLoomFeed.dnp01.toFixed(1)} DNp04=${rLoomFeed.dnp04.toFixed(1)} Hz`);
console.log(`  Eye BM_InOm 120  : aDN1=${rEye.adn1.toFixed(1)} aDN2=${rEye.adn2.toFixed(1)} DNg12=${rEye.dng12.toFixed(1)} Hz`);
console.log(`  Ant JO 120       : DNg11=${rAnt.dng11.toFixed(1)} aDN1=${rAnt.adn1.toFixed(1)} Hz`);
console.log(`  Eye+Loom 150     : DNp01=${rEyeLoom.dnp01.toFixed(1)} DNp04=${rEyeLoom.dnp04.toFixed(1)} aDN1=${rEyeLoom.adn1.toFixed(1)} Hz`);

// Arc 4 Sleep Parity Check
const b4 = new EventDrivenSubBrain(conn);
b4.resetAll();
const pW1A = packPoi([[G.lh1_l, 150], [G.lh1_r, 150], [G.sugar_grn, 100], [G.pam_dan, 150]]);
const pW1B = packPoi([[G.lh2_l, 150], [G.lh2_r, 150], [G.bitter_grn, 100], [G.ppl1_dan, 150]]);
for (let bout = 0; bout < 2; bout++) {
  for (let s = 0; s < 5000; s++) b4.step(pW1A.idx, pW1A.rate, pW1A.len, true, false);
  for (let s = 0; s < 5000; s++) b4.step(pW1B.idx, pW1B.rate, pW1B.len, true, false);
}
const wG0 = new Float32Array(conn.nPlasticEdges);
for (let e = 0; e < conn.nPlasticEdges; e++) wG0[e] = b4.wPlastic[e];
b4.beginSleepConsolidation();
const pS1 = packPoi([[G.lh1_l, 150], [G.lh1_r, 150]]);
const pS2 = packPoi([[G.lh2_l, 150], [G.lh2_r, 150]]);
for (let s = 0; s < 4000; s++) b4.stepSleepConsolidate(pS1.idx, pS1.rate, pS1.len, false, false);
for (let s = 0; s < 4000; s++) b4.stepSleepConsolidate(pS2.idx, pS2.rate, pS2.len, false, false);
b4.lockSleepBaseline();
for (const p of [pS1, pS2, pS2, pS1]) {
  for (let s = 0; s < 8000; s++) b4.stepSleepConsolidate(p.idx, p.rate, p.len, true, false);
}
b4.endSleepConsolidation();
let maxDG = 0;
for (let e = 0; e < conn.nPlasticEdges; e++) if (conn.plLobe[e] === 1) maxDG = Math.max(maxDG, Math.abs(b4.wPlastic[e] - wG0[e]));
const lp = b4.computeOdorMemoryByLobe();
console.log(`  Arc4 Sleep Parity: max|dG|=${maxDG.toFixed(6)} | ab=(${lp.ab1.toFixed(3)}, ${lp.ab2.toFixed(3)}) | upd=${b4.abSleepUpdates}`);

const checks = [
  ['V5_1 Clean LB3bc Sugar->MN9 >= 50 Hz', rSug.mn9L >= 50],
  ['V5_2 Clean LB1ad Bitter supp >= 50%', rBit.mn9L <= rSug.mn9L * 0.5],
  ['V5_3 Looming fires DNp01/04 >= 50 Hz', rLoomFeed.dnp01 >= 50 && rLoomFeed.dnp04 >= 50],
  ['V5_4 Looming aborts MN9 >= 25%', rLoomFeed.mn9L <= rSug.mn9L * 0.75],
  ['V5_5 Eye BM_InOm -> aDN1 >= 10 Hz', rEye.adn1 >= 10],
  ['V5_6 Ant JO -> DNg11 >= 3 Hz', rAnt.dng11 >= 3],
  ['V5_7 Looming fires during grooming', rEyeLoom.dnp01 >= 50 && rEyeLoom.dnp04 >= 50],
  ['V5_8 Arc4 Sleep Δγ==0 & bidir α/β', maxDG === 0 && lp.ab1 > 0.8 && lp.ab2 < -0.8],
];
console.log('\n=== v5.0 GATE SUMMARY ===');
let allOk = true;
for (const [nm, ok] of checks) {
  console.log(`  ${nm.padEnd(40)}: ${ok ? 'PASS' : 'FAIL'}`);
  if (!ok) allOk = false;
}
process.exit(allOk ? 0 : 1);
