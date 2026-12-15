/** Recompute the offline draft study from the frozen token transcripts. */
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { propose } from './rule.mjs'

const read = name => readFileSync(new URL(name, import.meta.url))
const sha = data => createHash('sha256').update(data).digest('hex')
const hashPattern = /^[0-9a-f]{64}$/
const stop = 151643

// Ordered CORE 61 records for 1..8 positions. Each count excludes embeddings.
const records = [264988, 266416, 267844, 269272, 270700, 272128, 273556, 274984]

export function round(positions, extra = 0) {
  assert(Number.isInteger(positions) && positions >= 1 && positions <= 8)
  assert(Number.isInteger(extra) && extra >= 0 && extra < positions)
  // Open or continue, embedding proofs, one weight stream, extra RMS operations.
  return 1 + positions + records[positions - 1] + extra
}

function sequential(start, outputs) {
  let total = 0
  for (let i = 0; i < outputs; i++) total += round(start + i)
  return total
}

export function count(inputCount, draft, reference) {
  const d = draft.length
  if (inputCount > 8) return {status: 'tooLong'}
  assert(inputCount >= 1 && inputCount + d <= 8 && d <= 2)
  const goal = Math.min(9 - inputCount, reference.length, 3)
  assert(goal > 0)
  let matched = 0
  while (matched < d && matched < goal && draft[matched] === reference[matched]) {
    matched++
  }
  // The winner at the first wrong proposal still belongs to the true prefix.
  // A stop ends the reference, so a bonus token cannot extend it.
  const committed = Math.min(goal, matched + 1)
  const serialTx = sequential(inputCount, goal) + 1
  const proposalTx = round(inputCount + d, d)
    + sequential(inputCount + committed, goal - committed) + 1
  const status = !d ? (inputCount === 8 ? 'noRoom' : 'abstain')
    : matched === d ? 'full' : matched ? 'partial' : 'firstMiss'
  if (status === 'firstMiss') assert.equal(proposalTx - serialTx, 1430 * d)
  if (!d) assert.equal(proposalTx, serialTx)
  return {status, goal, matched, committed, serialTx, proposalTx}
}

function summary(rows) {
  const eligible = rows.filter(r => r.status !== 'tooLong')
  const attempted = eligible.filter(r => r.draft.length > 0)
  const misses = attempted.filter(r => r.status === 'firstMiss')
  const sum = (xs, f) => xs.reduce((n, x) => n + f(x), 0)
  const frequency = status => rows.filter(r => r.status === status).length
  function costs(xs) {
    const serialTx = sum(xs, r => r.serialTx)
    const proposalTx = sum(xs, r => r.proposalTx)
    return {
      serialTx, proposalTx,
      serialTestLamports: (serialTx + xs.length) * 5000,
      proposalTestLamports: (proposalTx + xs.length) * 5000,
      reducedPct: serialTx ? +(100 * (1 - proposalTx / serialTx)).toFixed(3) : null
    }
  }
  const firstMissOverheadTx = sum(misses, r => r.proposalTx - r.serialTx)
  return {
    prompts: rows.length, priced: eligible.length, tooLong: frequency('tooLong'),
    noRoom: frequency('noRoom'), abstain: frequency('abstain'), attempts: attempted.length,
    full: frequency('full'), partial: frequency('partial'), firstMiss: misses.length,
    proposedTokens: sum(attempted, r => r.draft.length),
    matchedTokens: sum(attempted, r => r.matched),
    targetTokens: sum(eligible, r => r.goal),
    firstMissOverheadTx, firstMissOverheadTestLamports: firstMissOverheadTx * 5000,
    pricedCost: costs(eligible), attemptedCost: costs(attempted)
  }
}

export function study() {
  const manifest = read('freeze.sha256')
  assert.equal(sha(manifest), '0b0d0466f72d462418375f7cece98cb0dda0ffbea1700d3bc9ec853631ff9caf')
  for (const line of manifest.toString().trim().split('\n')) {
    const [digest, name] = line.split('  ')
    assert.equal(sha(read(name)), digest, name)
  }
  const input = read('proposals.json')
  const output = read('reference.jsonl')
  assert.equal(sha(input), 'ab2e5c86444565d726e4241186183c2b7c3e1108cc0d249cb0449e8a28cddde9')
  assert.equal(sha(output), 'd82571792c0f2315c70f0a4d4f25593dbc78bcc5e01e172bbbc4c44d01b02adb')
  const proposals = JSON.parse(input)
  const refs = output.toString().trim().split('\n').map(line => JSON.parse(line))
  const groups = JSON.parse(read('prompts.json'))
  const originals = Object.entries(groups).flatMap(([group, prompts]) =>
    prompts.map((prompt, i) => ({group, id: group + '-' + (i + 1), prompt})))
  assert.equal(new Set(originals.map(x => x.prompt)).size, 64)
  assert.equal(refs.length, originals.length)
  assert.equal(proposals.length, originals.length)
  const rows = proposals.map(({id, group, prompt, ids, draft}, i) => {
    const ref = refs[i]
    assert.deepEqual({id, group, prompt}, originals[i])
    assert.equal(id, ref.id)
    assert.deepEqual(ids, ref.ids)
    assert.deepEqual(propose(ids), draft)
    assert(ids.length && [...ids, ...ref.generated].every(t => Number.isInteger(t) && t >= 0 && t < 151936))
    assert(ref.generated.length >= 1 && ref.generated.length <= 3)
    assert(ref.generated.slice(0, -1).every(t => t < stop))
    assert(ref.generated.length === 3 || ref.generated.at(-1) >= stop)
    assert(ref.hashes.length === ref.generated.length && ref.hashes.every(h => hashPattern.test(h)))
    return {id, group, prompt, ids, draft, ...ref, ...count(ids.length, draft, ref.generated)}
  })
  const selected = rows.find(r => r.matched === 2) || rows.find(r => r.matched > 0)
    || rows.find(r => r.draft.length > 0)
  const totals = {all: summary(rows)}
  for (const group of Object.keys(groups)) totals[group] = summary(rows.filter(r => r.group === group))
  return {rows, totals, selected}
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const {rows, totals, selected} = study()
  const report = process.argv.includes('--rows') ? rows : {selectedCase: selected.id, estimates: totals}
  console.log(JSON.stringify(report, null, 2))
}
