import { createHash, hash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import { inflateRawSync } from 'node:zlib';
import { deepStrictEqual, equal, ok } from 'node:assert/strict';
import {
  archiveHash, modelHash, wireRoot, receiptRoot, transcript, predictions,
  first, second, scoresPerPrediction, checkRow, checkControl,
} from './baseline.mjs';

// This reader accepts one byte-exact archive. Verify it before decoding.
// No extraction, path resolution from members, or general-purpose ZIP parsing.
function openArchive(path) {
  equal(statSync(path).size, 30051892, 'Capture size mismatch');
  const archive = readFileSync(path);
  equal(hash('sha256', archive), archiveHash, 'Capture SHA-256 mismatch');
  let offset = 0;
  return function next(name) {
    const header = archive.subarray(offset, offset + 30);
    equal(header.readUInt32LE(), 0x04034b50);
    equal(header.readUInt16LE(6), 0);
    equal(header.readUInt16LE(8), 8);
    const size = header.readUInt32LE(18);
    const start = offset + 30 + header.readUInt16LE(26);
    equal(archive.subarray(offset + 30, start).toString(), name);
    const data = start + header.readUInt16LE(28);
    offset = data + size;
    const json = inflateRawSync(archive.subarray(data, offset), { maxOutputLength: 8 * 1024 * 1024 });
    equal(json.length, header.readUInt32LE(22));
    return JSON.parse(json);
  };
}

function checkPosition(p, events) {
  const projection = predictions.includes(p);
  const checkpointHash = createHash('sha256');
  const scoreHash = createHash('sha256');
  let step = 0, phase = 0, checkpoints = 0, scores = 0;
  let peakCU = 0, computeUnits = 0, winner = null, best = -Infinity;
  for (const { row, out } of events) {
    equal(out[0], 51);
    equal(out[1], p);
    equal(out[5], phase);
    equal(out[6], Number(predictions.includes(p - 1)));
    equal(out.readUInt32LE(8), step);
    equal(out.readUInt32LE(12), transcript[p]);
    equal(out.at(-1), 1);
    const layer = out[2], stage = out[3], flag = out[4];
    const terminal = projection && step === 11545;
    equal(out[7], Number(terminal && (p === 12 || p === 26)));
    if (stage === 22) {
      ok(projection && layer === 28 && step >= 10236, 'Unexpected output page');
      equal(flag, terminal ? 2 : 0);
      const data = out.subarray(28, -1);
      equal(out.readUInt32LE(16), scores, 'Score offset mismatch');
      equal(data.length, terminal ? 92 * 4 : 116 * 4);
      scoreHash.update(data);
      for (let i = 0; i < data.length; i += 4) {
        const value = data.readFloatLE(i);
        ok(Number.isFinite(value), 'Nonfinite output score');
        if (value > best) {
          winner = scores;
          best = value;
        }
        scores++;
      }
      equal(out.readUInt32LE(20), winner, 'Wrong running maximum ID');
      equal(out.readFloatLE(24), best, 'Wrong running maximum score');
    } else if (flag === 1) {
      equal(out.length, 49);
      equal(layer, checkpoints === 0 ? 255 : Math.floor((checkpoints - 1) / 20));
      equal(stage, checkpoints === 0 ? 0 : ((checkpoints - 1) % 20) + 1);
      checkpointHash.update(out.subarray(16, 48));
      checkpoints++;
    } else {
      equal(flag, 0);
      equal(out.length, 17);
    }
    const phases = stage === 9 && p >= 10 ? (p < 20 ? 2 : 4) : 1;
    if (++phase === phases) {
      step++;
      phase = 0;
    }
    computeUnits += row.cu;
    peakCU = Math.max(peakCU, row.cu);
  }
  equal(step, projection ? 11546 : 10235);
  equal(phase, 0);
  equal(checkpoints, 561);
  equal(scores, projection ? scoresPerPrediction : 0);
  equal(winner, projection ? transcript[p + 1] : null);
  return { position: p, input: transcript[p], calls: events.length, computeUnits, peakCU,
    checkpoints, checkpointSha256: checkpointHash.digest('hex'), scores,
    scoreSha256: projection ? scoreHash.digest('hex') : null, winner };
}

export function inspectCapture(path) {
  const next = openArchive(path);
  const final = next('final.json');
  const initial = next('start.json');
  const closing = next('close.json');
  equal(final.model, modelHash);
  equal(final.version, '4.4.2');
  equal(final.ticks, 8);
  equal(final.bankCount, 1348);
  equal(final.elapsed, 1730.387);
  equal(final.positions.length, 27);
  deepStrictEqual(initial.request, { prompt: first, count: 3, turns: [{ suffix: second, count: 3 }] });
  deepStrictEqual(initial.request, final.request);
  equal(closing.length, 1);

  const wires = createHash('sha256');
  const receipts = createHash('sha256');
  const seen = new Set();
  const samples = [], positions = [];
  let nonce = 0, lastSlot = 0, fees = 0, wireBytes = 0;

  // Wires use submission order. Return data uses decoder cursor order,
  // since local block production can reorder pulses within a group.
  function signed(row) {
    const { tx, out, wire } = checkRow(row);
    const id = tx.signature.toString('hex');
    ok(!seen.has(id), 'Repeated transaction signature');
    seen.add(id);
    wires.update(hash('sha256', wire, 'buffer'));
    wireBytes += wire.length;
    fees += row.fee;
    return { row, tx, out };
  }
  function record({ row, tx, out }) {
    ok(row.slot >= lastSlot, 'Out-of-order slot');
    lastSlot = row.slot;
    const fields = Buffer.alloc(16);
    fields.writeBigUInt64LE(BigInt(row.slot));
    fields.writeUInt32LE(row.cu, 8);
    fields.writeUInt32LE(row.fee, 12);
    receipts.update(tx.signature).update(fields).update(hash('sha256', out, 'buffer'));
  }
  function control(position, row) {
    const event = signed(row);
    checkControl(event.tx, event.out, position);
    record(event);
    samples.push({ position, ...row });
  }
  for (let p = 0; p < 27; p++) {
    const rows = next('position-' + p + '.json');
    if (p === 0 || p === 13) control(p, rows.shift());
    const events = rows.map(row => {
      const ev = signed(row);
      equal(ev.tx.kind, 'pulse');
      equal(ev.tx.position, p);
      equal(ev.tx.nonce, ++nonce, 'Unexpected pulse nonce');
      if (ev.out[4] === 2) samples.push({ position: p, ...row });
      return ev;
    });
    events.sort((a, b) => a.out.readUInt32LE(8) - b.out.readUInt32LE(8) || a.out[5] - b.out[5]);
    for (const event of events) record(event);
    const result = checkPosition(p, events);
    equal(result.calls, final.positions[p].pulses);
    equal(result.winner, final.positions[p].output);
    positions.push(result);
  }
  control(27, closing[0]);
  equal(nonce, 289419);
  equal(seen.size, 289422);
  equal(wireBytes, 81617113);
  equal(fees, 1447115000);
  equal(final.start - final.end, fees);
  equal(wires.digest('hex'), wireRoot, 'Different wire digest');
  equal(receipts.digest('hex'), receiptRoot, 'Different receipt digest');
  return {
    archiveSha256: archiveHash, modelSha256: modelHash, wireRoot, receiptRoot,
    positions, samples,
  };
}
