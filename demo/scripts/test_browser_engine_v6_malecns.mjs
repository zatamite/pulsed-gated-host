// Node.js parity gate for Window Into the Mind v6.0 MaleCNS Brain+VNC tab (MCSUB01).
// Verifies EVERY wired GO / CONDITIONAL_GO circuit on real MaleCNS v1.0 min_w=1 edges.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MaleCNSSubConnectome, EventDrivenMaleCNSBrain } from '../web/src/maleCnsEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const binPath = path.resolve(__dirname, '../assets/malecns_subconnectome_v6.bin');
const buf = fs.readFileSync(binPath);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);

console.log('=== Node.js Browser Engine v6.0 MaleCNS Brain+VNC Parity Gate ===');
const conn = MaleCNSSubConnectome.fromArrayBuffer(ab);
console.log(`Loaded MCSUB01: ${(ab.byteLength / 1e6).toFixed(3)} MB | N=${conn.nNeurons} | E=${conn.nEdges}`);

const G = conn.groups;
function runStim(pairs, durMs = 700, warmupMs = 150) {
  const brain = new EventDrivenMaleCNSBrain(conn, 42);
  let total = 0;
  for (const [arr] of pairs) total += arr.length;
  const idx = new Int32Array(total);
  const rate = new Float32Array(total);
  let p = 0;
  for (const [arr, hz] of pairs) {
    for (let i = 0; i < arr.length; i++) {
      idx[p] = arr[i];
      rate[p] = hz;
      p++;
    }
  }
  const nWarm = Math.round(warmupMs / brain.dt);
  const nMeas = Math.round((durMs - warmupMs) / brain.dt);
  for (let s = 0; s < nWarm; s++) brain.step(idx, rate, total, false);
  brain.resetWindow();
  for (let s = 0; s < nMeas; s++) brain.step(idx, rate, total, false);
  return brain.getRatesHz((durMs - warmupMs) * 1e-3);
}

const esc = runStim([[G.lplc2, 150], [G.lc4, 150]]);
console.log(`  Escape Loom 150  : GF=${esc.dnp01_gf.toFixed(1)} TTMn=${esc.ttmn.toFixed(1)} DLMab=${esc.dlmn_ab.toFixed(1)} Hz`);

const eye = runStim([[G.bm_inom, 120]]);
console.log(`  Eye BM_InOm 120  : aDN1=${eye.adn1.toFixed(1)} T1=${eye.t1_leg.toFixed(2)} T2=${eye.t2_leg.toFixed(2)} T3=${eye.t3_leg.toFixed(2)} Hz`);

const ant = runStim([[G.jo_groom, 120]]);
console.log(`  Ant JO 120       : aDN1=${ant.adn1.toFixed(1)} DNg11=${ant.dng11.toFixed(1)} T1=${ant.t1_leg.toFixed(2)} T2=${ant.t2_leg.toFixed(2)} T3=${ant.t3_leg.toFixed(2)} Hz`);

const song = runStim([[G.p1_strict, 100]]);
console.log(`  Courtship P1 100 : pIP10=${song.pip10.toFixed(1)} dPR1=${song.dpr1.toFixed(1)} vMS=${song.vms11_16.toFixed(1)} wSteer=${song.wing_steer.toFixed(2)} Hz`);

const songLoom = runStim([[G.p1_strict, 100], [G.lplc2, 150], [G.lc4, 150]]);
console.log(`  P1 + Loom 150    : GF=${songLoom.dnp01_gf.toFixed(1)} TTMn=${songLoom.ttmn.toFixed(1)} pIP10=${songLoom.pip10.toFixed(1)} dPR1=${songLoom.dpr1.toFixed(1)} vMS=${songLoom.vms11_16.toFixed(1)} Hz`);

const sug = runStim([[G.sugar_lb3bc, 150]]);
const sugLoom = runStim([[G.sugar_lb3bc, 150], [G.lplc2, 150], [G.lc4, 150]]);
console.log(`  Sugar / +Loom    : MN9=${sug.mn9.toFixed(1)} -> ${sugLoom.mn9.toFixed(1)} Hz`);

const checks = [
  ['MC_1 Escape GF->TTMn >= 30 Hz', esc.dnp01_gf >= 100 && esc.ttmn >= 30],
  ['MC_2 Ant JO T1 > T2/T3', ant.t1_leg > ant.t2_leg && ant.t1_leg > ant.t3_leg && ant.t1_leg >= 3],
  ['MC_3 Eye BM_InOm drives aDN1 >= 5 Hz', eye.adn1 >= 5],
  ['MC_4 P1 drives pIP10 + dPR1 + wingMNs', song.pip10 >= 10 && song.dpr1 >= 10 && song.wing_steer >= 5],
  ['MC_5 Loom interrupts courtship hubs', songLoom.dnp01_gf >= 100 && songLoom.ttmn >= 30 && songLoom.pip10 < 5 && songLoom.dpr1 < 5],
  ['MC_6 Compact asset < 6 MB', ab.byteLength < 6_000_000],
];

console.log('\n=== v6.0 MaleCNS GATE SUMMARY ===');
let fail = 0;
for (const [label, ok] of checks) {
  console.log(`  ${label.padEnd(40)} : ${ok ? 'PASS' : 'FAIL'}`);
  if (!ok) fail++;
}
process.exit(fail === 0 ? 0 : 1);
