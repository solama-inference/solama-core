import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { modelHash } from '../src/baseline.mjs';

const read = name => JSON.parse(readFileSync(new URL(
  '../experiments/stream60/' + name + '.json', import.meta.url
), 'utf8'));
const pins = read('pins');

test('all eight sequence lengths bind an ordered stream to a distinct root', () => {
  assert.deepEqual(pins.schedules.map(s => s.positions), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.equal(new Set(pins.schedules.map(s => s.root)).size, 8);
  for (const p of pins.schedules) {
    assert.match(p.root, /^[a-f0-9]{64}$/);
    assert.ok(Number.isSafeInteger(p.records) && p.records > 0);
  }
});

for (const [name, refs] of [
  ['verify2', ['ref2']], ['verify7', ['ref7']], ['verifyfollow', ['ref1', 'refnext']],
]) {
  test('streaming decoder agrees with independent reference and schedule in ' + name, () => {
    const run = read('evidence/' + name);
    assert.equal(run.model, modelHash);
    assert.equal(run.program, pins.program);
    assert.equal(run.mode, 'LiteSVM');
    assert.equal(run.complete, true);
    assert.equal(run.results.length, refs.length);
    let records = 0;
    for (const [i, round] of run.results.entries()) {
      const ref = read('evidence/' + refs[i]);
      const n = round.inputs.length;
      const schedule = pins.schedules[n - 1];
      assert.equal(ref.model, modelHash);
      assert.deepEqual(round.inputs, ref.ids);
      assert.deepEqual(ref.ids, ref.positions.map(p => p.token));
      assert.ok(ref.positions.every(p => p.layers.length === 28));
      assert.equal(round.scoreSHA256, ref.positions.at(-1).logits);
      assert.equal(round.outputId, ref.positions.at(-1).top);
      assert.equal(round.predictionScores, 151936);
      assert.equal(round.checkpointHashes, n * (28 * 20 + 1));
      assert.equal(round.scheduleRoot, schedule.root);
      assert.equal(round.records, schedule.records + n);
      if (i) {
        const prev = run.results[i - 1];
        assert.deepEqual(round.inputs, [...prev.inputs, prev.outputId]);
      }
      records += round.records;
    }
    const capacity = run.results.at(-1).inputs.length;
    assert.equal(run.jobBytes, 21504 + capacity * 136112 + run.window * 3840);
    assert.equal(run.jobRefund, run.deposit);
    assert.equal(run.total, records + 1 + run.results.length + run.queued);
    assert.equal(run.fees, (run.total + 1) * 5000);
    assert.ok(run.maxWire <= 4096 && run.peak <= 1400000);
  });
}
