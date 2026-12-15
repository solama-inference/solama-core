// Qwen2.5 V3 decoder. The dot-product helpers retain binary32 operation order.
const D: usize = 1536;
const KV: usize = 256;
const F: usize = 8960;
const MAX: usize = 8;
const POSITIONS: usize = 16;
const LAYERS: usize = 28;
#[repr(C)]
struct Pair {
    keys: [f32; KV],
    values: [f32; KV],
}
#[repr(C)]
struct Cache {
    // The decoder alone creates these commitments at the end of stage 8.
    hashes: [[[u8; 32]; POSITIONS]; LAYERS],
    // A layer can have at most 15 older tokens and at least one current one.
    prefix: [Pair; POSITIONS - 1],
}
#[repr(C)]
struct Act {
    scale: f32,
    a: [i8; 256],
}
#[repr(C)]
struct Packed {
    lanes: [u64; 64],
    sums: [i32; 16],
}
#[repr(C)]
struct Job {
    pos: u32,
    scale: f32,
    ss: f64,
    x: [f32; D],
    y: [f32; D],
    q: [f32; D],
    kv: Pair,
    gate: [f32; 256],
    up: [f32; 256],
    a: [Act; 7],
    packed: [Packed; 7],
}
#[repr(C)]
struct Span {
    p: *const u8,
    len: u64,
}
#[inline(never)]
unsafe fn hash(p: *const u8, n: usize) -> [u8; 32] {
    let mut out = [0; 32];
    let span = Span { p, len: n as u64 };
    if sol_sha256((&span as *const Span).cast(), 1, out.as_mut_ptr()) != 0 {
        panic!()
    }
    out
}
fn digest<T>(s: &[T]) -> [u8; 32] {
    unsafe { hash(s.as_ptr().cast(), s.len() * size_of::<T>()) }
}
fn u16at(s: &[u8], p: usize) -> usize {
    u16::from_le_bytes([s[p], s[p + 1]]) as usize
}
fn u32at(s: &[u8], p: usize) -> usize {
    u32::from_le_bytes(s[p..p + 4].try_into().unwrap()) as usize
}
#[inline(always)]
fn constant(c: &[u8], i: usize) -> f32 {
    f32::from_bits(unsafe { c.as_ptr().add(4 * i).cast::<u32>().read_unaligned() })
}
#[inline(always)]
fn half(h: usize) -> f32 {
    let e = (h >> 10) & 31;
    let m = (h & 1023) as u32;
    let v = if e == 0 {
        m as f32 * (1.0 / 16777216.0)
    } else {
        f32::from_bits((((e + 112) as u32) << 23) | (m << 13))
    };
    if h & 32768 != 0 {
        -v
    } else {
        v
    }
}
// Correctly rounded square root for positive normal binary32 RMS inputs.
// Scale the significand to an integer and round using the remainder.
fn sqrt(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32) - 127;
    let rad = ((bits & 0x7fffff | 0x800000) as u64) << (23 + (e & 1));
    let mut q = 0u64;
    for k in (0..24).rev() {
        let a = q | (1 << k);
        if a * a <= rad {
            q = a;
        }
    }
    if rad - q * q > q {
        q += 1
    }
    f32::from_bits(((((e >> 1) + 127) as u32) << 23).wrapping_add(q as u32 - 0x800000))
}
// exp evaluated in binary64 on [-ln(2)/2,ln(2)/2] before rounding to f32.
#[inline(never)]
fn exponential(x: f32) -> f32 {
    if x > 89.0 {
        return f32::INFINITY;
    }
    if x < -105.0 {
        return 0.0;
    }
    let t = x as f64;
    let k = (t * core::f64::consts::LOG2_E + if t < 0.0 { -0.5 } else { 0.5 }) as i32;
    let a = t - (k as f64) * core::f64::consts::LN_2;
    // Taylor coefficients are compile-time constants. No per-term divisions.
    let mut r = 1.0f64 / 6227020800.0;
    r = 1.0 / 479001600.0 + a * r;
    r = 1.0 / 39916800.0 + a * r;
    r = 1.0 / 3628800.0 + a * r;
    r = 1.0 / 362880.0 + a * r;
    r = 1.0 / 40320.0 + a * r;
    r = 1.0 / 5040.0 + a * r;
    r = 1.0 / 720.0 + a * r;
    r = 1.0 / 120.0 + a * r;
    r = 1.0 / 24.0 + a * r;
    r = 1.0 / 6.0 + a * r;
    r = 1.0 / 2.0 + a * r;
    r = 1.0 / 1.0 + a * r;
    r = 1.0 / 1.0 + a * r;
    (r * f64::from_bits(((k + 1023) as u64) << 52)) as f32
}
#[inline(always)]
fn sc(w: &[u8], j: usize) -> i32 {
    (if j < 4 {
        w[j + 4] & 63
    } else {
        (w[j + 8] & 15) | ((w[j] >> 6) << 4)
    }) as i32
}
#[inline(always)]
fn mn(w: &[u8], j: usize) -> i32 {
    (if j < 4 {
        w[j + 8] & 63
    } else {
        (w[j + 8] >> 4) | ((w[j + 4] >> 6) << 4)
    }) as i32
}
#[inline(never)]
fn embed(j: &mut Job, page: &[u8], lo: usize, n: usize) {
    let row = 0;
    for b in lo..lo + n {
        let p = (row * 6 + b) * 144;
        let w = &page[p..p + 144];
        let d = half(u16at(w, 0));
        let m = half(u16at(w, 2));
        for g in 0..8 {
            let mul = d * sc(w, g) as f32;
            let bias = m * mn(w, g) as f32;
            for k in 0..32 {
                let x = (w[16 + (g >> 1) * 32 + k] >> ((g & 1) * 4)) & 15;
                j.x[b * 256 + g * 32 + k] = mul * x as f32 - bias;
            }
        }
    }
}
#[inline(never)]
fn rms(j: &mut Job, lo: usize, n: usize) {
    let mut ss = if lo == 0 { 0.0 } else { j.ss };
    for &v in &j.x[lo..lo + n] {
        ss += (v * v) as f64;
    }
    j.ss = ss;
    if lo + n == D {
        j.scale = 1.0 / sqrt((ss / (D as f64)) as f32 + 0.000001);
    }
}
#[inline(never)]
fn pack(j: &mut Job, stage: u8, b: usize, params: &[u8]) {
    let mut values = [0f32; 256];
    let mut peak = 0.0f32;
    for k in 0..256 {
        let i = b * 256 + k;
        let x = match stage {
            2 => j.x[i] * j.scale * constant(params, i),
            14 => j.x[i] * j.scale * constant(params, D + i),
            10 => j.y[i],
            18 => j.up[k],
            _ => panic!(),
        };
        values[k] = x;
        if x.to_bits() & 0x7fffffff > peak.to_bits() & 0x7fffffff {
            peak = x;
        }
    }
    let s = if peak == 0.0 { 0.0 } else { -127.0 / peak };
    let v = &mut j.a[b];
    v.scale = if s == 0.0 { 0.0 } else { 1.0 / s };
    for k in 0..256 {
        // Adding 1.5*2^23 implements ties-to-even for the bounded [-127,127] interval.
        v.a[k] = ((values[k] * s + 12582912.0).to_bits() as i32 - 0x4b400000) as i8;
    }

    let p = &mut j.packed[b];
    for g in 0..16 {
        let mut sum = 0;
        for k in 0..16 {
            sum += v.a[g * 16 + k] as i32;
        }
        p.sums[g] = sum;
        for k in 0..4 {
            let pos = g * 16 + (k / 2) * 8 + (k & 1);
            let mut poly = 0u64;
            for i in 0..4 {
                poly = (poly << 16).wrapping_add(v.a[pos + 2 * i] as u64);
            }
            p.lanes[4 * g + k] = poly;
        }
    }
}
include!("../../compact61/src/fast.rs");
include!("../../compact61/src/dot.rs");

// The first six packed blocks remain live for subsequent gate/up tiles.
// Only the temporary seventh block feeds the next down-projection column.
#[inline(never)]
fn fuse(j: &mut Job) {
    for i in 0..256 {
        let g = j.gate[i];
        j.up[i] *= g / (1.0 + exponential(-g));
    }
    pack(j, 18, 6, &[]);
}

// Whole-row projection is used only for the final vocabulary sweep.
#[inline(never)]
fn linear(j: &mut Job, stage: u8, page: &[u8], lo: usize, n: usize, unit: usize) {
    assert!(stage == 22 && unit == 210);
    let mut at = 0;
    for y in &mut j.y[lo..lo + n] {
        let mut v = 0.0;
        for (i, a) in j.a[..6].iter().enumerate() {
            let w = &page[at..at + unit];
            v = fa(v, dot6(w, a, &j.packed[i]));
            at += unit;
        }
        *y = v;
    }
}
#[inline(never)]
fn rotate(j: &mut Job, stage: u8, lo: usize, n: usize, params: &[u8]) {
    let t = j.pos as usize;
    let base = 3 * D + 2 * KV + t * 128;
    let bias = if stage == 6 { 2 * D } else { 3 * D };
    let q: &mut [f32] = if stage == 6 { &mut j.q } else { &mut j.kv.keys };
    for h in lo..lo + n {
        for k in 0..64 {
            let a = h * 128 + k;
            let x = q[a] + constant(params, bias + a);
            let y = q[a + 64] + constant(params, bias + a + 64);
            let c = constant(ROT, base + k - 5120);
            let s = constant(ROT, base + k + 64 - 5120);
            q[a] = x * c - y * s;
            q[a + 64] = x * s + y * c;
        }
    }
}
// Restore the exact causal order: prior passes, preceding lanes, current lane.
#[inline(never)]
fn attention_range(j: &mut Job, prefix: &[Pair], before: &[Job], lo: usize, n: usize) {
    assert!(prefix.len() + before.len() == j.pos as usize && j.pos < POSITIONS as u32);
    assert!(lo <= D / 128 && n <= D / 128 - lo);
    for h in lo..lo + n {
        attention(j, prefix, before, h);
    }
}

#[inline(never)]
fn attention(j: &mut Job, prefix: &[Pair], before: &[Job], h: usize) {
    let n = prefix.len() + before.len() + 1;
    let mut weights = [0f32; POSITIONS];
    let mut peak = -1e30f32;
    let o = (h / 6) * 128;
    for t in 0..n {
        let keys = if t < prefix.len() {
            &prefix[t].keys
        } else if t == n - 1 {
            &j.kv.keys
        } else {
            &before[t - prefix.len()].kv.keys
        };
        let mut lanes = [0f32; 4];
        for k in 0..128 {
            lanes[k & 3] += j.q[h * 128 + k] * keys[o + k];
        }
        let z = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) * 0.0883883476483;
        weights[t] = z;
        if z > peak {
            peak = z
        }
    }
    let mut den = 0f32;
    for weight in &mut weights[..n] {
        *weight = exponential(*weight - peak);
        den += *weight;
    }
    let inv = 1.0 / den;
    for k in 0..128 {
        let mut z = 0.0;
        for (t, prev) in prefix.iter().enumerate() {
            z += weights[t] * prev.values[o + k];
        }
        for (t, prev) in before.iter().enumerate() {
            z += weights[prefix.len() + t] * prev.kv.values[o + k];
        }
        z += weights[n - 1] * j.kv.values[o + k];
        j.y[h * 128 + k] = z * inv;
    }
}
#[inline(never)]
fn apply(j: &mut Job, stage: u8, lo: usize, n: usize, page: &[u8], params: &[u8], _unit: usize) {
    match stage {
        0 => embed(j, page, lo, n),
        1 | 13 => rms(j, lo, n),
        2 | 10 | 14 => {
            for b in lo..lo + n {
                pack(j, stage, b, params);
            }
        }
        6 | 7 => rotate(j, stage, lo, n, params),
        8 => {
            for i in lo..lo + n {
                j.kv.values[i] += constant(params, 3 * D + KV + i);
            }
        }
        12 | 20 => {
            for i in lo..lo + n {
                j.x[i] += j.y[i];
            }
        }
        _ => panic!(),
    }
}
#[inline(never)]
fn checkpoint(j: &Job, stage: u8) -> [u8; 32] {
    match stage {
        0 | 12 | 20 => digest(&j.x),
        1 | 13 => digest(&[j.scale]),
        2 | 10 | 14 => digest(&j.a[..6]),
        3 | 6 => digest(&j.q),
        4 | 7 => digest(&j.kv.keys),
        5 | 8 => digest(&j.kv.values),
        9 | 11 | 19 => digest(&j.y),
        _ => panic!(),
    }
}
