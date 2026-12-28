// brainPersistence.js — Zero-backend FLYBRN01 binary codec & IndexedDB storage
// Pure ES module (no external dependencies; runs in Web Workers and Node.js).
// Binary layout (~250 KB for 62,261 plastic KC->MBON edges):
//   Bytes 0..7   : ASCII magic 'FLYBRN01'
//   Bytes 8..11  : uint32 LE jsonByteLen
//   Bytes 12..15 : uint32 LE nPlasticEdges
//   Bytes 16..   : UTF-8 JSON metadata zero-padded to 4-byte alignment
//   Remaining    : raw Float32Array wPlastic (nPlasticEdges * 4 bytes)

const MAGIC = 'FLYBRN01';
const HEADER_BYTES = 16;
const FORMAT_VERSION = 1;
const IDB_NAME = 'WindowIntoTheMindDB';
const IDB_VERSION = 1;
const IDB_STORE = 'brains';
const IDB_KEY = 'autosave';

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export function encodeFlyBrain(meta, wPlastic) {
  if (!(wPlastic instanceof Float32Array)) {
    throw new TypeError('wPlastic must be a Float32Array');
  }
  const nEdges = wPlastic.length;
  const payloadMeta = { ...meta, version: FORMAT_VERSION };
  const jsonBytes = textEncoder.encode(JSON.stringify(payloadMeta));
  const paddedJsonLen = (jsonBytes.byteLength + 3) & ~3;
  const totalBytes = HEADER_BYTES + paddedJsonLen + nEdges * 4;

  const buf = new ArrayBuffer(totalBytes);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);

  for (let i = 0; i < 8; i++) u8[i] = MAGIC.charCodeAt(i);
  dv.setUint32(8, jsonBytes.byteLength, true);
  dv.setUint32(12, nEdges, true);
  u8.set(jsonBytes, HEADER_BYTES);

  const weightsView = new Float32Array(buf, HEADER_BYTES + paddedJsonLen, nEdges);
  weightsView.set(wPlastic);
  return buf;
}

export function decodeFlyBrain(arrayBuffer, expectedPlasticEdges) {
  if (!(arrayBuffer instanceof ArrayBuffer)) {
    throw new Error('Expected an ArrayBuffer');
  }
  if (arrayBuffer.byteLength < HEADER_BYTES) {
    throw new Error('File too small to be a FLYBRN01 brain snapshot');
  }
  const u8 = new Uint8Array(arrayBuffer);
  let magic = '';
  for (let i = 0; i < 8; i++) magic += String.fromCharCode(u8[i]);
  if (magic !== MAGIC) {
    throw new Error(`Invalid brain file magic: "${magic}" (expected "${MAGIC}")`);
  }

  const dv = new DataView(arrayBuffer);
  const jsonByteLen = dv.getUint32(8, true);
  const nEdges = dv.getUint32(12, true);
  const paddedJsonLen = (jsonByteLen + 3) & ~3;
  const expectedTotal = HEADER_BYTES + paddedJsonLen + nEdges * 4;

  if (arrayBuffer.byteLength !== expectedTotal) {
    throw new Error(
      `Corrupt FLYBRN01 byte length: got ${arrayBuffer.byteLength}, expected ${expectedTotal}`
    );
  }
  if (expectedPlasticEdges !== undefined && nEdges !== expectedPlasticEdges) {
    throw new Error(
      `Plastic edge count mismatch: got ${nEdges}, expected ${expectedPlasticEdges}`
    );
  }

  const jsonSlice = u8.subarray(HEADER_BYTES, HEADER_BYTES + jsonByteLen);
  let meta;
  try {
    meta = JSON.parse(textDecoder.decode(jsonSlice));
  } catch (err) {
    throw new Error(`Invalid FLYBRN01 metadata JSON: ${err.message}`);
  }
  if (!meta || meta.version !== FORMAT_VERSION) {
    throw new Error(`Unsupported FLYBRN01 version: ${meta?.version}`);
  }

  const wPlastic = new Float32Array(
    arrayBuffer.slice(HEADER_BYTES + paddedJsonLen, expectedTotal)
  );
  for (let i = 0; i < wPlastic.length; i++) {
    if (!Number.isFinite(wPlastic[i])) {
      throw new Error(`Non-finite synaptic weight at index ${i}`);
    }
  }
  return { meta, wPlastic };
}

function openBrainDB() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      resolve(null);
      return;
    }
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB open failed'));
  });
}

export async function idbSaveFlyBrain(arrayBuffer) {
  const db = await openBrainDB();
  if (!db) return false;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, 'readwrite');
    tx.objectStore(IDB_STORE).put(arrayBuffer, IDB_KEY);
    tx.oncomplete = () => { db.close(); resolve(true); };
    tx.onerror = () => { db.close(); reject(tx.error || new Error('IndexedDB save failed')); };
    tx.onabort = () => { db.close(); reject(tx.error || new Error('IndexedDB save aborted')); };
  });
}

export async function idbLoadFlyBrain() {
  const db = await openBrainDB();
  if (!db) return null;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, 'readonly');
    const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
    req.onsuccess = () => {
      db.close();
      const val = req.result;
      if (val instanceof ArrayBuffer) resolve(val);
      else if (val && val.buffer instanceof ArrayBuffer) {
        resolve(val.buffer.slice(val.byteOffset, val.byteOffset + val.byteLength));
      } else resolve(null);
    };
    req.onerror = () => { db.close(); reject(req.error || new Error('IndexedDB load failed')); };
  });
}

export async function idbClearFlyBrain() {
  const db = await openBrainDB();
  if (!db) return;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, 'readwrite');
    tx.objectStore(IDB_STORE).delete(IDB_KEY);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error || new Error('IndexedDB clear failed')); };
    tx.onabort = () => { db.close(); reject(tx.error || new Error('IndexedDB clear aborted')); };
  });
}
