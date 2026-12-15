import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = name => JSON.parse(readFileSync(
  new URL('../experiments/' + name + '.json', import.meta.url), 'utf8'
));
const agave = id => read((id === 60 ? 'stream60' : 'compact61') + '/evidence/agave');
const compact = agave(61);
const baseline = agave(60);

test('validator runs use identical inputs and return identical vocabulary scores', () => {
  const a = baseline.summary;
  const b = compact.summary;
  assert.equal(b.version, 61);
  assert.equal(a.window, b.window);
  assert.deepEqual(a.prediction.inputs, b.prediction.inputs);
  assert.equal(a.prediction.scoreSHA256, b.prediction.scoreSHA256);
  assert.equal(a.prediction.outputId, b.prediction.outputId);
  assert.equal(b.checkpoints, b.prediction.inputs.length * (16 * 28 + 1));
  assert.equal(b.jobBytes, 21504 + 28400 * b.prediction.inputs.length + 3840 * b.window);
  assert.ok(b.jobBytes < a.jobBytes);
  assert.deepEqual(b.prediction, read('compact61/evidence/verify7').results[0]);
});

test('compact job accounting includes every signed frame and queue drain', () => {
  const { summary: b, events, capture } = compact;
  assert.equal(events.start.network, 'loopback');
  assert.equal(events.test.status, 0);
  assert.equal(events.deployed.dump_sha256, b.programSHA256);
  assert.equal(b.programSHA256, read('compact61/pins').program);
  assert.equal(events.closed.programdata_closed, true);
  assert.equal(b.modelBytesPreloaded, 0);
  assert.ok(b.complete && b.maxCU <= 1400000 && b.maxWire <= 4096);
  assert.equal(b.drains, b.queued);
  assert.equal(b.txs, 2 + b.drains + b.prediction.records);
  assert.equal(b.finalized, b.txs);
  assert.equal(b.fees, 5000 * (b.txs + 1));
  assert.equal(events.closed.test_delta_lamports, b.fees);
  assert.equal(capture.rows, b.txs);
  assert.match(capture.sha256, /^[a-f0-9]{64}$/);
});

test('the packing bound charges only for the measured quantized payload', () => {
  const traffic = read('compact61/evidence/traffic');
  const b = compact.summary;
  assert.equal(traffic.program, b.programSHA256);
  assert.equal(traffic.scheduleRoot, b.prediction.scheduleRoot);
  assert.equal(traffic.parameterBytes, Object.values(traffic.bytesByGroup).reduce((x, y) => x + y, 0));
  assert.equal(traffic.bytesByGroup.outputProjection, 151936 * 1260);
  assert.equal(traffic.signedBytes, b.wireBytes);
  assert.equal(traffic.actualJobTransactions, b.txs);
  const floor = Math.ceil(traffic.parameterBytes / 4096);
  assert.equal(traffic.minimumTransactionsForPayloadAlone, floor);
  assert.equal(traffic.maximumTransactionReductionPercent, Number((100 * (1 - floor / b.txs)).toFixed(4)));
});
