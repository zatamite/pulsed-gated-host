// test_browser_engine.mjs — 4-Gate Parity & Retention Verification for browser brainEngine.js
// Runs the exact FLYSUB01 sub-connectome used by GitHub Pages inside Node.js!

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SubConnectome, EventDrivenSubBrain } from '../web/src/brainEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BIN_PATH = path.resolve(__dirname, '../assets/v783_subconnectome.bin');

const raw = fs.readFileSync(BIN_PATH);
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const conn = SubConnectome.fromArrayBuffer(ab);
console.log(`=== Node.js Browser Engine Parity Gate (FLYSUB01) ===`);
console.log(`Loaded N=${conn.nNeurons} | E_static=${conn.nStaticEdges} | E_plastic=${conn.nPlasticEdges}`);

const brain = new EventDrivenSubBrain(conn);
console.log(`Tagged KCs: LH1=${brain.nKcTag1}, LH2=${brain.nKcTag2}`);

function makePoi(pairs) {
  const idx = new Int32Array(pairs.length);
  const rate = new Float32Array(pairs.length);
  for (let i = 0; i < pairs.length; i++) { idx[i] = pairs[i][0]; rate[i] = pairs[i][1]; }
  return { idx, rate, len: pairs.length };
}

function runProbe(label, pairs, durMs = 1000, doPlast = false) {
  brain.resetActivityOnly();
  const poi = makePoi(pairs);
  const steps = Math.round(durMs / brain.dt);
  const t0 = performance.now();
  for (let s = 0; s < steps; s++) brain.step(poi.idx, poi.rate, poi.len, doPlast, false);
  const wallS = (performance.now() - t0) / 1000.0;
  const sec = durMs / 1000.0;
  const mn9 = brain.cntMn9 / sec;
  const dl = brain.cntDna02L / sec;
  const dr = brain.cntDna02R / sec;
  const rt = sec / Math.max(1e-6, wallS);
  console.log(`  ${label.padEnd(24)} | wall=${wallS.toFixed(3)}s (${rt.toFixed(2)}x RT) | MN9=${mn9.toFixed(1)} Hz | DNa02 L-R=${(dl - dr >= 0 ? '+' : '') + (dl - dr).toFixed(1)} Hz`);
  return { mn9, dl, dr, rt };
}

const G = conn.groups;
const rSug = runProbe('Sugar 200Hz (1s)', [...G.sugar_grn].map((i) => [i, 200]));
const rBoth = runProbe('Sugar+Bitter (1s)', [...[...G.sugar_grn].map((i) => [i, 200]), ...[...G.bitter_grn].map((i) => [i, 200])]);
const rLh1 = runProbe('LH_Odor1 150L/30R (1s)', [...[...G.lh1_l].map((i) => [i, 150]), ...[...G.lh1_r].map((i) => [i, 30])]);
const supp = rSug.mn9 > 1e-3 ? (1 - rBoth.mn9 / rSug.mn9) * 100 : 0;

// Gate 4: Real plasticity & 5s wash retention (local vs nogate)
function testWash(mode) {
  brain.resetAll();
  brain.gateMode = mode;
  // Train LH1 + PAM (1.5s) then LH2 + PPL1 (1.5s)
  const lh1Pam = makePoi([
    ...[...G.lh1_l].map((i) => [i, 150]), ...[...G.lh1_r].map((i) => [i, 150]),
    ...[...G.pam_dan].map((i) => [i, 120]),
  ]);
  const lh2Ppl1 = makePoi([
    ...[...G.lh2_l].map((i) => [i, 150]), ...[...G.lh2_r].map((i) => [i, 150]),
    ...[...G.ppl1_dan].map((i) => [i, 120]),
  ]);
  const wash = makePoi([
    ...[...G.blended_dist].map((i) => [i, 130]),
    ...[...G.ppl1_dan].map((i) => [i, 35]),
  ]);
  for (let s = 0; s < 15000; s++) brain.step(lh1Pam.idx, lh1Pam.rate, lh1Pam.len, true, false);
  for (let s = 0; s < 15000; s++) brain.step(lh2Ppl1.idx, lh2Ppl1.rate, lh2Ppl1.len, true, false);
  const wPre = new Float32Array(brain.wPlastic);
  const pre = brain.computeOdorMemory();
  brain.resetWindowCounters();
  for (let s = 0; s < 50000; s++) brain.step(wash.idx, wash.rate, wash.len, true, false);
  const post = brain.computeOdorMemory();
  let sq = 0;
  for (let e = 0; e < wPre.length; e++) { const d = brain.wPlastic[e] - wPre[e]; sq += d * d; }
  const washDeltaL2 = Math.sqrt(sq) / brain.wInitNorm;
  const avgGate = brain.cntGateSamples ? brain.sumGateMbon / brain.cntGateSamples : 0;
  console.log(`  Wash [${mode.padEnd(6)}] | pre=(${pre.mem1.toFixed(3)}, ${pre.mem2.toFixed(3)}) -> post=(${post.mem1.toFixed(3)}, ${post.mem2.toFixed(3)}) | washΔL2=${washDeltaL2.toFixed(4)} | gate=${(avgGate * 100).toFixed(1)}%`);
  return { pre, post, washDeltaL2, avgGate };
}

console.log('\nPlasticity & 5s Wash Retention (exact Suite 2A metric):');
const wLoc = testWash('local');
const wGlo = testWash('global');
const wNo = testWash('nogate');

const g1 = rSug.mn9 >= 80;
const g2 = supp >= 90;
const g3 = (rLh1.dl - rLh1.dr) >= 30;
const g4 = wLoc.pre.mem1 > 0.05 && wLoc.pre.mem2 < -0.05 &&
           wLoc.washDeltaL2 < wGlo.washDeltaL2 && wGlo.washDeltaL2 < wNo.washDeltaL2 &&
           wLoc.avgGate < 0.25 && wLoc.avgGate < wGlo.avgGate;

console.log('\n=== GATE SUMMARY ===');
console.log(`  G1 Sugar MN9>=80 Hz        : ${g1 ? 'PASS' : 'FAIL'} (${rSug.mn9.toFixed(1)} Hz)`);
console.log(`  G2 Bitter supp>=90%        : ${g2 ? 'PASS' : 'FAIL'} (${supp.toFixed(1)}%)`);
console.log(`  G3 LH1 DNa02 L-R>=+30 Hz   : ${g3 ? 'PASS' : 'FAIL'} (${(rLh1.dl - rLh1.dr).toFixed(1)} Hz)`);
console.log(`  G4 Suite2A washΔL2 order   : ${g4 ? 'PASS' : 'FAIL'} (local=${wLoc.washDeltaL2.toFixed(4)} [${(wLoc.avgGate*100).toFixed(1)}%] < global=${wGlo.washDeltaL2.toFixed(4)} [${(wGlo.avgGate*100).toFixed(1)}%] < nogate=${wNo.washDeltaL2.toFixed(4)} [${(wNo.avgGate*100).toFixed(1)}%])`);

if (!(g1 && g2 && g3 && g4)) process.exit(1);
