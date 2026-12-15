#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { deepStrictEqual } from 'node:assert/strict';
import { checkSummary } from './src/baseline.mjs';
import { inspectCapture } from './src/capture.mjs';

const usage = 'Usage: node verify.mjs [--capture PATH/TO/dialog.zip]';
const args = process.argv.slice(2);
if (args.length === 1 && args[0] === '--help') {
  console.log(usage);
} else if (args.length && (args.length !== 2 || args[0] !== '--capture')) {
  console.error(usage);
  process.exitCode = 2;
} else {
  try {
    const fixture = JSON.parse(readFileSync(new URL('./fixtures/dialog.json', import.meta.url), 'utf8'));
    const result = checkSummary(fixture);
    console.log('CORE 51  /  Private Agave 4.4.2  /  Two-turn conversation');
    console.log('Verified 9 signed sample transactions and 10 Ed25519 signatures.');
    if (args.length) {
      console.log('Inspecting the full capture locally…');
      deepStrictEqual(inspectCapture(args[1]), fixture, 'Capture differs from bundled evidence');
      console.log('Verified all signed transactions, receipt digests, checkpoint hashes and score maxima.');
    } else {
      console.log('The following totals come from the bundled summary. Use --capture for a full audit.');
    }
    const fmt = n => n.toLocaleString('en-US');
    console.log('Qwen2.5-1.5B-Instruct · 28 layers · 27 input positions · 6 predictions');
    console.log(fmt(result.transactions) + ' transactions · ' + fmt(result.signatures) + ' signatures');
    console.log(fmt(result.scores) + ' scores · ' + fmt(result.checkpoints) + ' checkpoint hashes');
    console.log(fmt(result.computeUnits) + ' compute units · ' + fmt(result.peakCU) + ' peak');
    console.log('This checks recorded evidence. It does not re-run the model or prove consensus.');
  } catch (error) {
    console.error('Verification failed: ' + error.message);
    process.exitCode = 1;
  }
}
