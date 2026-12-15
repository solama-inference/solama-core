// Polynomial dot products over four 16-bit limbs. Inputs use the CORE 48 Q8 pack.
// Signed centering lets us accumulate eight Q6 products or thirty-two Q4 products
// before extracting the high coefficient. Those bounds hold for every Q8 value
// in [-127,127]. The lower three coefficients contain at most 3/4 as many terms.
#[inline(always)]
fn prepare_dot(p: &mut Packed, values: &[i8; 256]) {
    for g in 0..8 {
        let mut sum = 0u64;
        for k in 0..8 {
            let pos = g * 32 + (k / 2) * 8 + (k & 1);
            let mut poly = 0u64;
            for i in 0..4 {
                poly = (poly << 16).wrapping_add(values[pos + 2 * i] as u64);
            }
            p.lanes[8 * g + k] = poly;
            sum = sum.wrapping_add(poly);
        }
        // The high limb of the correction alone equals -8 * sum(x).
        // All lower limbs after rounding lie in [8384, 57152] for Q8 [-127,127].
        p.centers[g] = 0x0000800080008000u64.wrapping_sub(sum.wrapping_mul(0x0008000800080008));
    }
}

const fn top_bit() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 2;
    while i < 256 {
        table[i] = 1 + table[i >> 1];
        i += 1;
    }
    table
}
static TOP: [u8; 256] = top_bit();

// Multiply one normal binary32 value by an exactly representable integer.
// Keep both original rounding boundaries: the scale is rounded before entry.
#[inline(always)]
fn scale_sum(scale: f32, sum: i32) -> f32 {
    let n = sum.unsigned_abs() as u64;
    let bits = scale.to_bits() as u64;
    let exp = bits & 0x7f80_0000;
    if n.wrapping_sub(1) >= (1 << 24) || exp.wrapping_sub(1 << 23) > (229 << 23) {
        return scale * (sum as f32);
    }
    let product = ((bits & 0x7f_ffff) | 0x80_0000) * n;
    let mut hi = product >> 23;
    let mut shift = 0;
    if hi >= 65536 {
        hi >>= 16;
        shift += 16;
    }
    if hi >= 256 {
        hi >>= 8;
        shift += 8;
    }
    shift += TOP[(hi & 255) as usize] as u32;
    let mantissa = product >> shift;
    let rounded = ((product << 1) + (1u64 << shift) - 1 + (mantissa & 1)) >> (shift + 1);
    let sign = (bits ^ (sum as u64)) & 0x8000_0000;
    f32::from_bits((sign + exp + ((shift as u64) << 23) + rounded - 0x80_0000) as u32)
}

#[inline(always)]
fn take_top(v: u64) -> i32 {
    (v.wrapping_add(0x0000800080008000) >> 48) as i16 as i32
}

#[inline(always)]
fn centered<const B: u64, const M: u64>(w: u64, x: &[u64; 64], k: usize) -> u64 {
    let even = (w & M).wrapping_sub(B);
    let odd = ((w >> 8) & M).wrapping_sub(B);
    even.wrapping_mul(x[k])
        .wrapping_add(odd.wrapping_mul(x[k + 1]))
}

#[inline(always)]
fn load(s: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(s[p..p + 8].try_into().unwrap())
}

#[inline(always)]
fn q4_group<const G: usize>(w: &[u8; 144], p: &Packed) -> i32 {
    let term = |k: usize| {
        let q = load(w, 16 + (G >> 1) * 32 + k * 8) >> ((G & 1) * 4);
        centered::<0, 0x000f000f000f000f>(q, &p.lanes, 8 * G + 2 * k)
    };
    let total = term(0)
        .wrapping_add(term(1))
        .wrapping_add(term(2))
        .wrapping_add(term(3))
        .wrapping_add(p.centers[G]);
    (total as i64 >> 48) as i32
}

// Keep one group live at a time. Inlining all groups into the caller causes
// excessive spills on the ten-register sBPF target. Each half carries an
// independent signed 32-bit result, never a packed 64-bit accumulator.
#[inline(never)]
fn q4_terms<const G: usize>(w: &[u8; 144], p: &Packed) -> u64 {
    let bias = (p.centers[G] as i64 >> 48) as i32;
    let sum = (q4_group::<G>(w, p) - bias) * sc(w, G);
    let sub = -bias * mn(w, G);
    ((sub as u64) << 32) | (sum as u32 as u64)
}

#[inline(never)]
fn dot4(w: &[u8], a: &Act, p: &Packed) -> f32 {
    let p = core::hint::black_box(p);
    let w: &[u8; 144] = w.try_into().unwrap();
    let mut sum = 0i32;
    let mut sub = 0i32;
    macro_rules! group {
        ($g:literal) => {{
            let terms = q4_terms::<$g>(w, p);
            sum += terms as i32;
            sub += (terms >> 32) as i32;
        }};
    }
    group!(0);
    group!(1);
    group!(2);
    group!(3);
    group!(4);
    group!(5);
    group!(6);
    group!(7);
    fa(
        scale_sum(fm(half(u16at(w, 0)), a.scale), sum),
        -scale_sum(fm(half(u16at(w, 2)), a.scale), sub >> 3),
    )
}

#[inline(always)]
fn q6_group<const G: usize>(w: &[u8; 210], p: &Packed) -> i32 {
    let term = |k: usize| {
        let lo = load(w, (G >> 3) * 64 + (G & 3) * 16 + k * 8) >> (G & 4);
        let hi = load(w, 128 + (G >> 3) * 32 + (G & 1) * 16 + k * 8) >> (G & 6);
        let q = (lo & 0x0f0f0f0f0f0f0f0f) | ((hi & 0x0303030303030303) << 4);
        take_top(centered::<0x0020002000200020, 0x003f003f003f003f>(
            q,
            &p.lanes,
            G * 4 + 2 * k,
        ))
    };
    (term(0) + term(1)) * (w[192 + G] as i8 as i32)
}

#[inline(never)]
fn q6_pair<const L: usize, const R: usize>(w: &[u8; 210], p: &Packed) -> i32 {
    q6_group::<L>(w, p) + q6_group::<R>(w, p)
}

#[inline(never)]
fn dot6(w: &[u8], a: &Act, p: &Packed) -> f32 {
    let p = core::hint::black_box(p);
    let w: &[u8; 210] = w.try_into().unwrap();
    let sum = q6_pair::<0, 1>(w, p)
        + q6_pair::<2, 3>(w, p)
        + q6_pair::<4, 5>(w, p)
        + q6_pair::<6, 7>(w, p)
        + q6_pair::<8, 9>(w, p)
        + q6_pair::<10, 11>(w, p)
        + q6_pair::<12, 13>(w, p)
        + q6_pair::<14, 15>(w, p);
    scale_sum(fm(half(u16at(w, 208)), a.scale), sum)
}
