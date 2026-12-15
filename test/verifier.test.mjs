import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { checkControl, checkRow, checkSample, checkSummary, first, second } from '../src/baseline.mjs';
import { inspectCapture } from '../src/capture.mjs';
import { base64, parseTransaction } from '../src/message.mjs';

const fixture = new URL('../fixtures/dialog.json', import.meta.url);
const summary = JSON.parse(readFileSync(fixture, 'utf8'));
const open = summary.samples[0];
const pulse = summary.samples[1];
const append = summary.samples[4];
const close = summary.samples.at(-1);

test('bundled summary ties 27 positions to six predictions', () => {
  assert.deepEqual(checkSummary(summary), {
    transactions: 289422, signatures: 289423, testLamports: 1447115000,
    scores: 911616, checkpoints: 15147, peakCU: 1319266, computeUnits: 296105428272,
  });
});

test('both signed turns contain the expected ChatML inputs', () => {
  const a = checkSample(open);
  const b = checkSample(append);
  assert.equal(a.count, 2);
  assert.equal(b.count, 1);
  assert.deepEqual(a.ids, first);
  assert.deepEqual(b.ids, second);
  assert.equal(b.position, 13);
});

test('open rejects either invalid signature independently', () => {
  for (const offset of [1, 65]) {
    const bytes = base64(open.wire);
    bytes[offset] ^= 1;
    assert.throws(() => parseTransaction(bytes), /signature mismatch/);
  }
});

test('a one-bit change to the signed prompt invalidates the signature', () => {
  const bytes = base64(append.wire);
  bytes[bytes.length - 1] ^= 1;
  assert.throws(() => parseTransaction(bytes), /signature mismatch/);
});

test('truncated and noncanonical encodings fail closed', () => {
  assert.throws(() => parseTransaction(base64(close.wire).subarray(0, 42)), /Truncated/);
  assert.throws(() => base64(pulse.wire + ' '), /Noncanonical/);
  assert.throws(() => parseTransaction(Buffer.from([0x81, 0x00])), /Unsupported length/);
});

test('a valid append cannot replace the open message', () => {
  const { tx, out } = checkRow(append);
  assert.throws(() => checkControl(tx, out, 0), /append/);
});

test('a changed score winner is rejected even with an authentic input signature', () => {
  const out = base64(pulse.out);
  out[20] ^= 1;
  assert.throws(() => checkSample({ ...pulse, out: out.toString('base64') }), /winner/);
});

test('the closing transcript preserves which tokens the model produced', () => {
  const out = base64(close.out);
  out[11 + 11 * 5] = 0;
  assert.throws(() => checkSample({ ...close, out: out.toString('base64') }), /token source/);
});

test('compute and fee fields are checked separately from signatures', () => {
  assert.throws(() => checkRow({ ...open, fee: 5000 }), /fee/);
  assert.throws(() => checkRow({ ...pulse, cu: 1400001 }), /compute/);
});

test('missing positions, altered checkpoint digests, and reordered samples fail', () => {
  const missing = structuredClone(summary);
  missing.positions.pop();
  assert.throws(() => checkSummary(missing));
  const altered = structuredClone(summary);
  altered.positions[5].checkpointSha256 = '0'.repeat(64);
  assert.throws(() => checkSummary(altered), /Different benchmark fixture/);
  const reordered = structuredClone(summary);
  reordered.samples.reverse();
  assert.throws(() => checkSummary(reordered));
});

test('the full check rejects any other file before attempting decompression', () => {
  assert.throws(() => inspectCapture(fileURLToPath(fixture)), /Capture size mismatch/);
});
