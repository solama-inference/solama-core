import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { first, second, modelHash } from '../src/baseline.mjs';

const read = name => JSON.parse(readFileSync(new URL('../' + name, import.meta.url), 'utf8'));
const fixture = read('fixtures/dialog.json');
const ref = read('benchmarks/reference.json');
const comparison = read('benchmarks/comparison.json');

test('decoder runner uses the same two prompts as the signed capture', () => {
  assert.deepEqual(read('benchmarks/dialog.json'), {
    prompt: first, count: 3, turns: [{ suffix: second, count: 3 }],
  });
});

test('independent comparison digests match the recorded validator data', () => {
  assert.equal(ref.positions.length, 27);
  assert.deepEqual(ref.positions, fixture.positions.map(p => ({
    token: p.input, checkpoints: p.checkpointSha256, logits: p.scoreSha256, winner: p.winner,
  })));
  assert.equal(comparison.modelSha256, modelHash);
  assert.equal(comparison.positions, ref.positions.length);
  assert.equal(comparison.scores, fixture.positions.reduce((sum, p) => sum + p.scores, 0));
  assert.equal(comparison.checkpointHashes, fixture.positions.reduce((sum, p) => sum + p.checkpoints, 0));
  assert.deepEqual(comparison.tokens, ref.positions.flatMap(p => p.winner === null ? [] : [p.winner]));
});

test('each measured schedule accounts for all pages, attention phases and controls', () => {
  assert.deepEqual(comparison.runs.map(run => run.version), [51, 59]);
  for (const run of comparison.runs) {
    const prefill = run.version === 51 ? 10235 : 7771;
    const pulses = fixture.positions.map((row, pos) => {
      const phases = pos < 10 ? 1 : pos < 20 ? 2 : 4;
      return prefill + (phases - 1) * 28 * 6 + (row.scores ? 1311 : 0);
    });
    assert.deepEqual(run.pulsesByPosition, pulses);
    assert.equal(run.transactions, pulses.reduce((sum, n) => sum + n, 3));
    assert.equal(run.signatures, run.transactions + 1);
    assert.equal(run.testLamports, run.signatures * 5000);
    assert.ok(run.peakComputeUnits > 0 && run.peakComputeUnits <= 1400000);
    assert.ok(run.computeUnits <= run.peakComputeUnits * run.transactions);
  }
  const [baseline, optimized] = comparison.runs;
  assert.ok(optimized.computeUnits < baseline.computeUnits);
  assert.equal(baseline.transactions - optimized.transactions, 66528);
});
