import { hash } from 'node:crypto';
import { deepStrictEqual, equal, ok } from 'node:assert/strict';
import { base64, parseTransaction } from './message.mjs';

export const archiveHash = '3dd59f66c5546be54dfbc995d2eb6cd59a13ff45dceaf4c3c89a42d5684bf440';
export const modelHash = '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e';
export const wireRoot = '96f50e24b179133cd0e65c2c6735b31c5ba2751beafe9e3e186de729b258bc40';
export const receiptRoot = '918a4d4e283c3a3db5496ddbad0cc346658a5be280bcc1819052d87a0b1a8db1';
export const scoresPerPrediction = 151936;
export const first = [151644, 872, 198, 45764, 6303, 13, 151645, 198, 151644, 77091, 198];
export const second = [198, 151644, 872, 198, 38718, 13, 151645, 198, 151644, 77091, 198];
export const reply = [10331, 13, 151645];
export const transcript = [...first, ...reply, ...second, ...reply];
export const predictions = [10, 11, 12, 24, 25, 26];

export function checkControl(tx, out, position) {
  if (position === 27) {
    equal(tx.kind, 'close');
    equal(out.length, 152);
    equal(out.subarray(0, 8).toString(), 'SLMA0051');
    equal(out[8], 2);
    equal(out[9], 27);
    equal(out[10], 6);
    transcript.forEach((id, index) => {
      equal(out[11 + index * 5], Number(predictions.includes(index - 1)), 'Invalid token source');
      equal(out.readUInt32LE(12 + index * 5), id, 'Invalid closing transcript');
    });
    equal(out.at(-1), 1);
    return;
  }
  ok(position === 0 || position === 13, 'Unexpected control transaction');
  equal(tx.kind, position === 0 ? 'open' : 'append');
  equal(tx.position, position);
  equal(tx.budget, 3, 'Wrong prediction budget');
  deepStrictEqual(tx.ids, position === 0 ? first : second, 'Signed prompt IDs differ');
  ok(tx.data.equals(out), 'Input receipt differs from signed input');
}

export function checkRow(row) {
  const wire = base64(row.wire);
  const tx = parseTransaction(wire);
  const out = base64(row.out);
  ok(Number.isSafeInteger(row.slot) && row.slot > 0, 'Bad slot');
  ok(Number.isSafeInteger(row.cu) && row.cu > 0 && row.cu <= 1400000, 'Bad compute count');
  equal(row.fee, 5000 * tx.count, 'Unexpected test fee');
  return { wire, tx, out };
}

export function checkSample(sample) {
  const { tx, out } = checkRow(sample);
  if (tx.kind !== 'pulse') {
    checkControl(tx, out, sample.position);
  } else {
    const p = sample.position;
    equal(tx.position, p);
    ok(predictions.includes(p) && tx.nonce > 0 && tx.nonce <= 289419, 'Wrong prediction step');
    equal(out.length, 397);
    deepStrictEqual([...out.subarray(0, 8)],
      [51, p, 28, 22, 2, 0, Number(predictions.includes(p - 1)), Number(p === 12 || p === 26)]);
    equal(out.readUInt32LE(8), 11545);
    equal(out.readUInt32LE(12), transcript[p]);
    equal(out.readUInt32LE(16), scoresPerPrediction - 92);
    equal(out.readUInt32LE(20), transcript[p + 1], 'Recorded winner differs from transcript');
    ok(Number.isFinite(out.readFloatLE(24)) && out.at(-1) === 1, 'Malformed final score page');
  }
  return tx;
}

export function checkSummary(summary) {
  equal(summary.archiveSha256, archiveHash);
  equal(summary.modelSha256, modelHash);
  equal(summary.wireRoot, wireRoot);
  equal(summary.receiptRoot, receiptRoot);
  equal(summary.positions.length, 27);
  equal(summary.samples.length, 9);
  const sampleOrder = [0, 10, 11, 12, 13, 24, 25, 26, 27];
  const signatures = new Set();
  let sampleSignatureCount = 0;
  for (const [index, sample] of summary.samples.entries()) {
    equal(sample.position, sampleOrder[index]);
    const tx = checkSample(sample);
    equal(tx.kind, ({ 0: 'open', 13: 'append', 27: 'close' })[sample.position] ?? 'pulse');
    signatures.add(tx.signature.toString('hex'));
    sampleSignatureCount += tx.count;
  }
  equal(signatures.size, 9);
  equal(sampleSignatureCount, 10);
  let calls = 0, scores = 0, checkpoints = 0, peak = 0, units = 0;
  for (const [index, item] of summary.positions.entries()) {
    const prediction = predictions.includes(index);
    equal(item.position, index);
    equal(item.input, transcript[index]);
    equal(item.winner, prediction ? transcript[index + 1] : null);
    equal(item.scores, prediction ? scoresPerPrediction : 0);
    equal(item.checkpoints, 1 + 28 * 20);
    const phases = index < 10 ? 0 : index < 20 ? 168 : 504;
    equal(item.calls, (prediction ? 11546 : 10235) + phases);
    ok(/^[a-f0-9]{64}$/.test(item.checkpointSha256));
    if (prediction) ok(/^[a-f0-9]{64}$/.test(item.scoreSha256));
    else equal(item.scoreSha256, null);
    calls += item.calls;
    scores += item.scores;
    checkpoints += item.checkpoints;
    peak = Math.max(peak, item.peakCU);
    units += item.computeUnits;
  }
  for (const index of [0, 4, 8]) units += summary.samples[index].cu;
  const transactions = calls + 3;
  const signatureCount = transactions + 1;
  equal(transactions, 289422);
  equal(scores, 911616);
  equal(checkpoints, 15147);
  equal(peak, 1319266);
  equal(units, 296105428272);
  equal(hash('sha256', JSON.stringify(summary)), '081d4aa1e5386d89efd252df4dc7336ea68a551907f46f7a87a3e9d7a074c733', 'Different benchmark fixture');
  return { transactions, signatures: signatureCount, testLamports: signatureCount * 5000,
    scores, checkpoints, peakCU: peak, computeUnits: units };
}
