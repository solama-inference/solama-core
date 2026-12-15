// Recreate 64 positions of Qwen's rotary table with the reference engine's
// binary32 angle recurrence. The layout builder checks the resulting digest.
const f = Math.fround;
const table = Buffer.alloc(64 * 128 * 4);
const ratio = f(Math.pow(1e6, -2 / 128));
for (let t = 0; t < 64; t++) {
  let angle = 1;
  for (let i = 0; i < 64; i++) {
    const phase = f(t * angle);
    table.writeFloatLE(Math.cos(phase), 4 * (t * 128 + i));
    table.writeFloatLE(Math.sin(phase), 4 * (t * 128 + 64 + i));
    angle = f(angle * ratio);
  }
}
process.stdout.write(table);
