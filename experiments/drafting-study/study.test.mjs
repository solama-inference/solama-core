import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import {count, round, study} from './study.mjs'

const {rows, totals, selected} = study()
const read = name => JSON.parse(readFileSync(new URL(name, import.meta.url)))

test('The precommitted 64 prompts and proposals match the reference IDs', () => {
  assert.equal(rows.length, 64)
  assert.equal(selected.id, 'copy-2')
  assert.deepEqual(totals, read('estimates.json'))
  for (const s of Object.values(totals)) {
    assert.equal(s.prompts, s.tooLong + s.noRoom + s.abstain + s.attempts)
    assert.equal(s.attempts, s.full + s.partial + s.firstMiss)
  }
})

test('No credit is given for matching a later ID after a mismatch', () => {
  const miss = count(6, [2, 3], [7, 3, 4])
  assert.equal(miss.matched, 0)
  assert.equal(miss.committed, 1)
  assert.equal(miss.proposalTx - miss.serialTx, 2860)
  const partial = count(6, [7, 2], [7, 3, 4])
  assert.equal(partial.matched, 1)
  assert.equal(partial.committed, 2)
  assert.equal(partial.proposalTx, round(8, 2) + round(8) + 1)
})

test('Stops, empty proposals and position limits', () => {
  assert.equal(count(6, [1, 2], [1, 151645]).committed, 2)
  assert.equal(count(6, [1, 2], [151645]).committed, 1)
  assert.equal(count(7, [], [1, 2, 3]).status, 'abstain')
  assert.equal(count(8, [], [2, 3, 4]).goal, 1)
  assert.deepEqual(count(9, [], [2, 3, 4]), {status: 'tooLong'})
  assert.throws(() => count(8, [1], [1, 2]))
})

test('Schedule arithmetic reproduces serial, accepted and missed two-output jobs', () => {
  const correct = count(1, [2701], [2701, 374])
  const wrong = count(1, [9867], [2701, 374])
  assert.equal(correct.serialTx, 531410)
  assert.equal(correct.proposalTx, 266421)
  assert.equal(wrong.proposalTx, 532840)
})

test('The selected local run matches the recorded serial winners and score hashes', () => {
  const raw = readFileSync(new URL('copy-2.json', import.meta.url))
  assert.equal(createHash('sha256').update(raw).digest('hex'),
    'eb7b4000521bf402936eb92b38941e8bbf92d9158316abb4617f2800aecb8633')
  const run = JSON.parse(raw)
  assert.equal(run.program, '0c43e29bd36bde018287f82d139614b0c356b193253491825678165e3f61c81c')
  assert.equal(run.model, '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e')
  assert.equal(run.mode, 'LiteSVM')
  assert.equal(run.complete, true)
  assert.equal(run.results.length, 1)
  const [result] = run.results
  assert.deepEqual(result.prompt, selected.ids)
  assert.deepEqual(result.proposals, selected.draft)
  assert.deepEqual(result.outputIds, selected.generated)
  assert.deepEqual(result.prefixWinners, selected.generated)
  assert.deepEqual(result.scoreSHA256, selected.hashes)
  assert.equal(result.checkpointHashes, 449 * (selected.ids.length + selected.draft.length))
  assert.equal(result.predictionScores, 151936 * (1 + selected.draft.length))
  assert.equal(result.records + 2, run.total)
  assert.equal(result.scheduleRoot, '400d5ec806032a5024ac764d6e2c1f0bd10afa53da0956282e221260dfe97c19')
  assert.equal(selected.serialTx, 820693)
  assert.equal(run.queued, 0)
  assert.equal(run.total, selected.proposalTx)
  assert.equal(run.fees, 5000 * (1 + run.total))
  assert.equal(run.jobRefund, run.deposit)
  assert(run.peak <= 1400000 && run.maxWire <= 4096)
})
