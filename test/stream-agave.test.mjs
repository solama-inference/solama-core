import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { createHash } from 'node:crypto';

const read = name => JSON.parse(readFileSync(
  new URL('../experiments/stream60/' + name + '.json', import.meta.url), 'utf8'
));
const { summary: job, capture, events } = read('evidence/agave');
const { start, deployed, closed } = events;
const run = read('evidence/verify7');

test('the isolated validator and the fresh local build agree on the program and prediction', () => {
  assert.equal(start.network, 'loopback');
  assert.equal(start.program_absent, true);
  assert.equal(start.genesis, job.genesis);
  assert.equal(deployed.program, job.program);
  assert.equal(deployed.sha256, deployed.dump_sha256);
  assert.equal(job.programSHA256, deployed.sha256);
  assert.equal(job.programSHA256, read('pins').program);
  assert.equal(job.modelBytesPreloaded, 0);
  assert.equal(events.test.status, 0);
  assert.equal(job.complete, true);
  assert.deepEqual(job.prediction, run.results[0]);
  assert.equal(job.checkpoints, job.prediction.checkpointHashes);
  assert.equal(job.cursor, job.prediction.records);
  assert.equal(job.queued, job.drains);
  assert.equal(job.finalized, job.cursor + job.drains + 2);
  assert.equal(job.txs, job.finalized);
  assert.equal(capture.rows, job.txs);
  assert.match(capture.sha256, /^[a-f0-9]{64}$/);
  assert.ok(job.maxWire <= 4096 && job.maxCU <= 1400000);
});

test('the closing record identifies the input, program result and cursor', () => {
  const close = Buffer.from(job.terminalHex, 'hex');
  assert.equal(close.length, 53);
  assert.equal(close.subarray(0, 8).toString(), 'SLMA0060');
  assert.equal(close.readUInt32LE(8), job.prediction.outputId);
  assert.equal(close.readUInt32LE(16), job.cursor);
  const ids = Buffer.alloc(4 * job.prediction.inputs.length);
  job.prediction.inputs.forEach((id, i) => ids.writeUInt32LE(id, i * 4));
  assert.deepEqual(close.subarray(20, 52), createHash('sha256').update(ids).digest());
  assert.equal(close[52], 1);
});

test('test fees reconcile with deployment, account closure and the job', () => {
  assert.equal(job.fees, (job.txs + 1) * 5000);
  assert.equal(closed.test_delta_lamports, job.fees);
  assert.equal(closed.programdata_closed, true);
  assert.equal(closed.gross_refund_lamports, deployed.programdata_lamports);
  assert.equal(closed.retained_program_lamports, deployed.program_lamports);
  const net = deployed.deploy_fee_lamports + closed.close_fee_lamports + deployed.program_lamports;
  assert.equal(closed.net_deploy_close_cost_lamports, net);
  // The faucet balance exceeds Number.MAX_SAFE_INTEGER. Use only recorded deltas here.
  // The replay verifier also reconciles absolute balances with Python integers.
});
