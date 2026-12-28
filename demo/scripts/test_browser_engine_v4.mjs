// test_browser_engine_v4.mjs — Node.js parity gate for FLYSUB03 (v4.0 Arc 4 Zero-Bypass)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SubConnectome, EventDrivenSubBrain } from '../web/src/brainEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BIN_PATH = path.resolve(__dirname, '../assets/v783_subconnectome_v4.bin');

const raw = fs.readFileSync(BIN_PATH);
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const conn = SubConnectome.fromArrayBuffer(ab);
const G = conn.groups;

console.log('=== Node.js Browser Engine v4.0 Parity Gate (FLYSUB03) ===');
console.log(`Loaded format=${conn.format} | aplMode=${conn.aplMode} | N=${conn.nNeurons} | E_st=${conn.nStaticEdges} | E_pl=${conn.nPlasticEdges} | E_cx=${conn.nCxPlasticEdges}`);
console.log('Lobe counts:', conn.plasticLobeCounts, '| v4Ready:', conn.v4Ready, '| cxPlasticReady:', conn.cxPlasticReady);

function cosBump(col, centerDeg, peakHz, baseHz = 2.0) {
  const rad = ((col * 45 - centerDeg) * Math.PI) / 180;
  return baseHz + (peakHz - baseHz) * Math.pow(0.5 * (1 + Math.cos(rad)), 2);
}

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

function runProbe(entries, durMs = 1000) {
  const brain = new EventDrivenSubBrain(conn);
  brain.resetAll();
  const { idx, rate, len } = packPoi(entries);
  const steps = Math.round(durMs / brain.dt);
  const t0 = performance.now();
  for (let s = 0; s < steps; s++) brain.step(idx, rate, len, false, false);
  const wallS = (performance.now() - t0) / 1000;
  const winS = durMs / 1000;
  return {
    wallS, rt: winS / wallS,
    mn9: brain.cntMn9 / winS,
    dnaLR: (brain.cntDna02L - brain.cntDna02R) / winS,
    cx: brain.decodeCompass(winS),
  };
}

// G1 & G2: Clean 20+20 ACh GRN Sugar/Bitter reflex under FullConnectomeGradedAPL(0.0008)
const rSug = runProbe([[G.sugar_grn, 200]], 1000);
const rBit = runProbe([[G.sugar_grn, 200], [G.bitter_grn, 200]], 1000);
const rLh1 = runProbe([[G.lh1_l, 150], [G.lh1_r, 30]], 1000);
console.log(`  G1 Sugar 200Hz        : MN9=${rSug.mn9.toFixed(1)} Hz (${rSug.rt.toFixed(2)}x RT)`);
console.log(`  G2 Sugar+Bitter       : MN9=${rBit.mn9.toFixed(1)} Hz`);
console.log(`  G3 LH1 150L/30R       : DNa02 L-R=${rLh1.dnaLR >= 0 ? '+' : ''}${rLh1.dnaLR.toFixed(1)} Hz`);

// G4 & G5 & G6: Wake-1 -> Sleep Consolidation (zero bypass, γ frozen) -> Exact γ Wipe
const brain = new EventDrivenSubBrain(conn);
brain.resetAll();
const pW1A = packPoi([[G.lh1_l, 150], [G.lh1_r, 150], [G.sugar_grn, 100], [G.pam_dan, 150]]);
const pW1B = packPoi([[G.lh2_l, 150], [G.lh2_r, 150], [G.bitter_grn, 100], [G.ppl1_dan, 150]]);
for (let bout = 0; bout < 2; bout++) {
  for (let s = 0; s < 5000; s++) brain.step(pW1A.idx, pW1A.rate, pW1A.len, true, false);
  for (let s = 0; s < 5000; s++) brain.step(pW1B.idx, pW1B.rate, pW1B.len, true, false);
}
const lobeW1 = brain.computeOdorMemoryByLobe();
let wakeDwG = 0, wakeNg = 0, wakeDwAb = 0, wakeNab = 0;
for (let e = 0; e < conn.nPlasticEdges; e++) {
  const d = Math.abs(brain.wPlastic[e] - conn.plWInit[e]);
  if (conn.plLobe[e] === 1) { wakeDwG += d; wakeNg++; }
  else if (conn.plLobe[e] === 2) { wakeDwAb += d; wakeNab++; }
}
wakeDwG /= Math.max(1, wakeNg); wakeDwAb /= Math.max(1, wakeNab);
const wGammaSnap = new Float32Array(conn.nPlasticEdges);
const wAbBefore = new Float32Array(conn.nPlasticEdges);
for (let e = 0; e < conn.nPlasticEdges; e++) { wGammaSnap[e] = brain.wPlastic[e]; wAbBefore[e] = brain.wPlastic[e]; }
console.log(`  G4 Post-Wake1 Lobes   : g=(${lobeW1.g1.toFixed(3)}, ${lobeW1.g2.toFixed(3)}) | ab=(${lobeW1.ab1.toFixed(3)}, ${lobeW1.ab2.toFixed(3)}) | mean|dw| g=${wakeDwG.toFixed(4)} ab=${wakeDwAb.toFixed(4)} (${(wakeDwG/Math.max(1e-6,wakeDwAb)).toFixed(2)}x)`);

// Real zero-bypass Sleep Consolidation (Settle 400ms each + ABBA 800ms each)
brain.beginSleepConsolidation();
const pS1 = packPoi([[G.lh1_l, 150], [G.lh1_r, 150]]);
const pS2 = packPoi([[G.lh2_l, 150], [G.lh2_r, 150]]);
for (let s = 0; s < 4000; s++) brain.stepSleepConsolidate(pS1.idx, pS1.rate, pS1.len, false, false);
for (let s = 0; s < 4000; s++) brain.stepSleepConsolidate(pS2.idx, pS2.rate, pS2.len, false, false);
brain.lockSleepBaseline();
for (const p of [pS1, pS2, pS2, pS1]) {
  for (let s = 0; s < 8000; s++) brain.stepSleepConsolidate(p.idx, p.rate, p.len, true, false);
}
brain.endSleepConsolidation();

let maxDeltaGamma = 0, meanDeltaAb = 0, nAb = 0;
for (let e = 0; e < conn.nPlasticEdges; e++) {
  if (conn.plLobe[e] === 1) maxDeltaGamma = Math.max(maxDeltaGamma, Math.abs(brain.wPlastic[e] - wGammaSnap[e]));
  if (conn.plLobe[e] === 2) { meanDeltaAb += Math.abs(brain.wPlastic[e] - wAbBefore[e]); nAb++; }
}
meanDeltaAb /= Math.max(1, nAb);
const lobePostSleep = brain.computeOdorMemoryByLobe();
console.log(`  G5 Post-Sleep (no-byp): max|Δγ|=${maxDeltaGamma.toFixed(6)} | mean|Δαβ|=${meanDeltaAb.toFixed(5)} | upd=${brain.abSleepUpdates} | ab=(${lobePostSleep.ab1.toFixed(3)}, ${lobePostSleep.ab2.toFixed(3)}) | PPL1αβ_base=${brain.rPpl1AbSlow.toFixed(1)}Hz PAMαβ_base=${brain.rPamAbSlow.toFixed(1)}Hz`);

const wiped = brain.wipeGammaMemory();
console.log(`  G6 Post-Wipe γ        : wipedEdges=${wiped.wipedEdges} | g=(${wiped.lobeMem.g1.toFixed(4)}, ${wiped.lobeMem.g2.toFixed(4)}) | ab=(${wiped.lobeMem.ab1.toFixed(3)}, ${wiped.lobeMem.ab2.toFixed(3)})`);

// G7: CX Compass sweep + FB1H Bitter > Sugar + real 839 hDelta_ab -> FC2AB goal writer
const angles = [0, 45, 90, 135, 180, -135, -90, -45];
const y = [];
for (const ang of angles) {
  const ents = [];
  for (let c = 0; c < 8; c++) {
    ents.push([G[`epg_c${c}`], cosBump(c, ang, 140, 2)]);
    ents.push([G[`fc2ab_c${c}`], cosBump(c, 0, 140, 2)]);
  }
  y.push(runProbe(ents, 600).dnaLR);
}
const meanY = y.reduce((a, b) => a + b, 0) / y.length;
const th = angles.map((a) => (a * Math.PI) / 180);
const S = th.map(Math.sin), C = th.map(Math.cos);
const bHat = S.reduce((a, s, i) => a + s * (y[i] - meanY), 0) / S.reduce((a, s) => a + s * s, 0);
const cHat = C.reduce((a, c, i) => a + c * (y[i] - meanY), 0) / C.reduce((a, c) => a + c * c, 0);
const ssRes = y.reduce((a, yi, i) => a + Math.pow(yi - (meanY + bHat * S[i] + cHat * C[i]), 2), 0);
const ssTot = y.reduce((a, yi) => a + Math.pow(yi - meanY, 2), 0);
const r2 = 1 - ssRes / Math.max(1e-9, ssTot);
const peak = Math.max(...y.map(Math.abs));

const odorA = [...G.odor_a_l, ...G.odor_a_r];
const rFbS = runProbe([[odorA, 150], [G.sugar_grn, 100], [G.pam_dan, 150]], 800);
const rFbB = runProbe([[odorA, 150], [G.bitter_grn, 100], [G.ppl1_dan, 150]], 800);
console.log(`  G7a CX Compass 8-ang  : peak=${peak.toFixed(1)} Hz | R2=${r2.toFixed(3)}`);
console.log(`  G7b Clean FB1H S / B  : Sugar=${rFbS.cx.fb1hHz.toFixed(1)} | Bitter=${rFbB.cx.fb1hHz.toFixed(1)} Hz`);

// G7c: Real 839 hDelta_ab -> FC2AB writer moves weights on Bitter contact
const bx = new EventDrivenSubBrain(conn); bx.resetAll(); bx.fb1hBaseHz = 28.0; bx.tonicHdab = 2.2;
const cxEnts = [[odorA, 150], [G.bitter_grn, 100], [G.ppl1_dan, 150]];
for (let c = 0; c < 8; c++) {
  cxEnts.push([G[`epg_c${c}`], cosBump(c, 45, 140, 2)]);
  cxEnts.push([G[`pfnd_c${c}`], cosBump(c, 45, 160, 0)]);
  cxEnts.push([G[`hdeltab_c${c}`], cosBump(c, 45, 300, 0)]);
}
const pCx = packPoi(cxEnts);
for (let s = 0; s < 10000; s++) {
  bx.step(pCx.idx, pCx.rate, pCx.len, false, false);
  if (s >= 1000 && (s + 1) % 100 === 0) bx.updateCxGoalWeights(true, 0.08);
}
let cxDw = 0;
for (let e = 0; e < conn.nCxPlasticEdges; e++) cxDw += Math.abs(bx.cxWPlastic[e] - conn.cxPlWInit[e]);
cxDw /= Math.max(1, conn.nCxPlasticEdges);
console.log(`  G7c Real CX GoalWrite : updates=${bx.cxUpdates} | mean|Δw|=${cxDw.toFixed(5)} | rFb1h=${bx.rFb1hFast.toFixed(1)} Hz`);

const checks = [
  ['G1 Sugar MN9>=80 Hz', rSug.mn9 >= 80],
  ['G2 Clean Bitter supp>=75%', rBit.mn9 <= rSug.mn9 * 0.25],
  ['G3 LH1 DNa02>=+30 Hz', rLh1.dnaLR >= 30],
  ['G4 Wake γ > 2x α/β mean|dw|', wakeDwG > wakeDwAb * 2.0 && Math.abs(lobeW1.g1) > Math.abs(lobeW1.ab1)],
  ['G5 Sleep Δγ==0 & bidir α/β (+1/-1)', maxDeltaGamma === 0 && meanDeltaAb > 0 && lobePostSleep.ab1 > 0.8 && lobePostSleep.ab2 < -0.8],
  ['G6 Wipe γ sets γ==0, keeps α/β', Math.abs(wiped.lobeMem.g1) === 0 && Math.abs(wiped.lobeMem.g2) === 0 && wiped.lobeMem.ab1 > 0.8 && wiped.lobeMem.ab2 < -0.8],
  ['G7a CX Compass R2>=0.70 & peak>=20', r2 >= 0.7 && peak >= 20],
  ['G7b Clean FB1H Bitter > Sugar', rFbB.cx.fb1hHz > rFbS.cx.fb1hHz + 5],
  ['G7c Real 839 CX GoalWrite Δw>0', bx.cxUpdates > 0 && cxDw > 0],
];
console.log('\n=== v4.0 GATE SUMMARY ===');
let allOk = true;
for (const [nm, ok] of checks) {
  console.log(`  ${nm.padEnd(36)}: ${ok ? 'PASS' : 'FAIL'}`);
  if (!ok) allOk = false;
}
process.exit(allOk ? 0 : 1);
