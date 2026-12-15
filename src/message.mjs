import { createPublicKey, verify } from 'node:crypto';
import { ok } from 'node:assert/strict';

// These two public keys belong to the disposable validator test accounts.
// The decoder address is the SHA-256 digest of decode51.so.
const payer = Buffer.from('0b8de9f9aa6d23202862e1c1d2f67682d931887182b302e316f0810933c53b72', 'hex');
const session = Buffer.from('ab60b039a0f5fb08beb67d128711c154f85ef5768d7eb9fdf75b0da4353d6751', 'hex');
const decoder = Buffer.from('38fe93e3102fa1b3fb72ed96e08208ef7f99f539d6f327207ed6eaa3f5908875', 'hex');
const system = Buffer.alloc(32);
const compute = Buffer.from('0306466fe5211732ffecadba72c39be7bc8ce5bbc5f7126b2c439b3a40000000', 'hex');
const firstBank = Buffer.from('d09460deb004761805ba20d789a6d5453be0badf35a2554df8fe30b4ae8c6d78', 'hex');
const signers = [payer, session].map(key => createPublicKey({
  key: Buffer.concat([Buffer.from('302a300506032b6570032100', 'hex'), key]),
  type: 'spki',
  format: 'der',
}));

export function base64(text) {
  ok(typeof text === 'string' && text.length <= 1644, 'Invalid encoded size');
  const bytes = Buffer.from(text, 'base64');
  ok(bytes.toString('base64') === text, 'Noncanonical base64');
  return bytes;
}

// Every compact length in this *particular* benchmark is below 128.
// Reject all other encodings and versioned messages rather than guessing.
export function parseTransaction(wire) {
  ok(wire.length <= 1232, 'Oversize transaction');
  let cursor = 0;
  function read(size) {
    const start = cursor;
    cursor += size;
    ok(cursor <= wire.length, 'Truncated transaction');
    return wire.subarray(start, cursor);
  }
  function length() {
    const n = read(1)[0];
    ok(n < 128, 'Unsupported length or message version');
    return n;
  }

  const count = length();
  ok(count === 1 || count === 2, 'Wrong signature count');
  const signatures = Array.from({ length: count }, () => read(64));
  const message = wire.subarray(cursor);
  ok(length() === count && length() === 0, 'Unexpected signing header');
  const readOnly = length();
  const keyCount = length();
  ok((keyCount === 4 || keyCount === 5) && keyCount === readOnly + 2, 'Wrong account count');
  const keys = Array.from({ length: keyCount }, () => read(32));
  ok(keys[0].equals(payer) && keys[1].equals(session), 'Wrong test accounts');
  for (const [i, signature] of signatures.entries()) {
    ok(verify(null, message, signers[i], signature), 'Ed25519 signature mismatch');
  }
  read(32); // The signed recent blockhash cannot establish historical freshness.
  const ixCount = length();
  ok(ixCount === keyCount - 3, 'Wrong instruction count');
  const instructions = Array.from({ length: ixCount }, () => {
    const program = read(1)[0];
    const accounts = read(length());
    const data = read(length());
    ok(program < keyCount && accounts.every(i => i < keyCount), 'Invalid account index');
    return { program: keys[program], accounts, data };
  });
  ok(cursor === wire.length, 'Trailing message bytes');

  const ix = instructions.at(-1);
  const bankIndex = ix.accounts[2];
  ok(ix.program.equals(decoder) && ix.accounts.length === 3 &&
    ix.accounts[0] === 1 && ix.accounts[1] === 0 && bankIndex >= 2 &&
    !keys[bankIndex].equals(decoder), 'Unexpected decoder or account ordering');
  const code = ix.data[0];
  ok(count === (code === 0 ? 2 : 1), 'Mismatched signer set');
  ok(ixCount === (code === 0 || code === 1 ? 2 : 1), 'Unexpected extra instruction');
  if (code !== 1) ok(keys[bankIndex].equals(firstBank), 'Unexpected initial weight account');
  const setup = instructions[0];
  if (code === 0) {
    const data = setup.data;
    ok(setup.program.equals(system) && setup.accounts.equals(Buffer.from([0, 1])) &&
      data.length === 52 && data.readUInt32LE() === 0 &&
      data.readBigUInt64LE(4) === 12672211200n && data.readBigUInt64LE(12) === 1820592n &&
      data.subarray(20).equals(decoder), 'Wrong create-account instruction');
  }
  const result = { count, signature: signatures[0], data: ix.data };
  if (code === 1) {
    ok(setup.program.equals(compute) && !setup.accounts.length &&
      setup.data.length === 5 && setup.data[0] === 2 && setup.data.readUInt32LE(1) === 1400000 &&
      !keys[bankIndex].equals(compute), 'Wrong compute limit or weight account');
    ok(ix.data.length === 6, 'Wrong pulse size');
    return { ...result, kind: 'pulse', position: ix.data[1], nonce: ix.data.readUInt32LE(2) };
  }
  if (code === 2) {
    ok(ix.data.length === 1, 'Invalid close instruction');
    return { ...result, kind: 'close' };
  }
  ok(code === 0 || code === 3, 'Unknown decoder instruction');
  const offset = code === 0 ? 2 : 3;
  ok(ix.data.length === offset + 44, 'Expected 11 input IDs');
  return {
    ...result,
    kind: code === 0 ? 'open' : 'append',
    position: code === 0 ? 0 : ix.data[1],
    budget: ix.data[offset - 1],
    ids: Array.from({ length: 11 }, (_, i) => ix.data.readUInt32LE(offset + 4 * i)),
  };
}
