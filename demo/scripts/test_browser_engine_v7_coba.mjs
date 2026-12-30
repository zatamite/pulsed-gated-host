// test_browser_engine_v7_coba.mjs — Real COBASUB1 sub-connectome & COBABrowserBrain Node test
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { COBASubConnectome, COBABrowserBrain, LaminaOFFFast, LaminaOFFSlow } from '../web/src/cobaEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const binPath = path.resolve(__dirname, '../assets/coba_subconnectome_v7.bin');
const buf = fs.readFileSync(binPath);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const conn = COBASubConnectome.fromArrayBuffer(ab);
console.log(`[V7 TEST] Loaded COBASUB1: N=${conn.nNeurons}, E=${conn.nEdges}, graded=${conn.meta.n_graded}`);

function runOpto(dirName, durMs = 450, mode = 'coba') {
  const b = new COBABrowserBrain(conn, 70);
  b.setMode(mode);
  const e = conn.eye;
  const fms = 2.0;
  const f2L = new LaminaOFFFast(e.l2_l.idx.length, fms);
  const f2R = new LaminaOFFFast(e.l2_r.idx.length, fms);
  const f3L = new LaminaOFFSlow(e.l3_l.idx.length, fms);
  const f3R = new LaminaOFFSlow(e.l3_r.idx.length, fms);
  const d2L = new Float32Array(e.l2_l.idx.length), d2R = new Float32Array(e.l2_r.idx.length);
  const d3L = new Float32Array(e.l3_l.idx.length), d3R = new Float32Array(e.l3_r.idx.length);
  const r2L = new Float32Array(e.l2_l.idx.length), r2R = new Float32Array(e.l2_r.idx.length);
  const r3L = new Float32Array(e.l3_l.idx.length), r3R = new Float32Array(e.l3_r.idx.length);
  const nFrames = Math.round(durMs / fms);
  const emptyI = new Int32Array(0), emptyR = new Float32Array(0);
  let start = 50;
  for (let fi = 0; fi < nFrames; fi++) {
    const tS = ((fi + 0.5) * fms) * 1e-3;
    const fill = (uA, out, dir) => {
      for (let i = 0; i < uA.length; i++) out[i] = Math.sin(2 * Math.PI * (1.5 * uA[i] + dir * 2.0 * tS)) < -0.5 ? 1 : 0;
    };
    const sgn = dirName === 'cw' ? 1 : -1;
    fill(e.l2_l.u, d2L, sgn); fill(e.l3_l.u, d3L, sgn);
    fill(e.l2_r.u, d2R, -sgn); fill(e.l3_r.u, d3R, -sgn);
    f2L.step(d2L, r2L); f2R.step(d2R, r2R); f3L.step(d3L, r3L); f3R.step(d3R, r3R);
    b.clearGradedDrive();
    b.setGradedDrive(e.l2_l.idx, r2L, 7.0); b.setGradedDrive(e.l2_r.idx, r2R, 7.0);
    b.setGradedDrive(e.l3_l.idx, r3L, 10.5); b.setGradedDrive(e.l3_r.idx, r3R, 10.5);
    if (fi === start) b.resetCounts();
    for (let s = 0; s < 20; s++) b.step(emptyI, emptyR, 0);
  }
  const durS = ((nFrames - start) * fms) * 1e-3;
  const rt = (k) => b.counts[k] / (durS * Math.max(1, conn.groups[k].length));
  return {
    t5a_r: rt('t5a_r'), t5b_r: rt('t5b_r'),
    hs_rl: rt('hs_r') - rt('hs_l'),
    dn15_rl: rt('dnp15_r') - rt('dnp15_l'),
    pop: b.totalSpikes / (durS * conn.nNeurons),
    finite: Number.isFinite(b.v[0]) && Number.isFinite(b.v[conn.nNeurons - 1]),
  };
}

function runAN(silAN, silSA, durMs = 400) {
  const b = new COBABrowserBrain(conn, 70);
  b.setSilencing(silAN, silSA);
  const G = conn.groups;
  const idx = new Int32Array(G.vnc_sens.length + G.odn1.length);
  const rate = new Float32Array(idx.length);
  let p = 0;
  for (let i = 0; i < G.vnc_sens.length; i++) { idx[p] = G.vnc_sens[i]; rate[p] = 75; p++; }
  for (let i = 0; i < G.odn1.length; i++) { idx[p] = G.odn1[i]; rate[p] = 100; p++; }
  const steps = Math.round(durMs / 0.1);
  for (let s = 0; s < steps; s++) b.step(idx, rate, p);
  const durS = durMs * 1e-3;
  const rt = (k) => b.counts[k] / (durS * Math.max(1, conn.groups[k].length));
  return { mdn: rt('mdn'), dna02: (rt('dna02_l') + rt('dna02_r')) / 2, dnp09: rt('dnp09'), pop: b.totalSpikes / (durS * conn.nNeurons) };
}

function runSugar(durMs = 400) {
  const b = new COBABrowserBrain(conn, 70);
  const G = conn.groups;
  const idx = Int32Array.from(G.sugar_lb3bc);
  const rate = new Float32Array(idx.length).fill(150);
  const steps = Math.round(durMs / 0.1);
  for (let s = 0; s < steps; s++) b.step(idx, rate, idx.length);
  const durS = durMs * 1e-3;
  return { mn9: b.counts.mn9 / (durS * conn.groups.mn9.length) };
}

const cw = runOpto('cw');
const ccw = runOpto('ccw');
const cuba = runOpto('cw', 150, 'cuba_exact');
const anInt = runAN(false, false);
const anSil = runAN(true, false);
const anSaSil = runAN(true, true);
const sug = runSugar();

console.log('OPTO CW  :', cw);
console.log('OPTO CCW :', ccw);
console.log('CUBA CW  :', cuba);
console.log('AN INTACT:', anInt);
console.log('AN SIL   :', anSil);
console.log('AN+SA SIL:', anSaSil);
console.log('SUGAR MN9:', sug);
