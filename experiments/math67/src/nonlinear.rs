// Split the exponential at powers of 2^(1/64). These are the nearest
// integers to 2^(38+i/64) for i in 0..64. Q38 retains 14 or 15 bits
// beyond the binary32 mantissa. Use the original binary64 path if the
// rounding decision is near a midpoint.
const EXP2_Q38: [i64; 64] = [
    274877906944,
    277871131102,
    280896949334,
    283955716566,
    287047791590,
    290173537103,
    293333319753,
    296527510181,
    299756483061,
    303020617151,
    306320295331,
    309655904650,
    313027836374,
    316436486026,
    319882253439,
    323365542800,
    326886762695,
    330446326160,
    334044650731,
    337682158486,
    341359276105,
    345076434909,
    348834070918,
    352632624901,
    356472542425,
    360354273909,
    364278274677,
    368245005013,
    372254930209,
    376308520629,
    380406251753,
    384548604245,
    388736063997,
    392969122196,
    397248275377,
    401574025482,
    405946879916,
    410367351613,
    414835959091,
    419353226514,
    423919683755,
    428535866454,
    433202316087,
    437919580025,
    442688211600,
    447508770168,
    452381821177,
    457307936232,
    462287693163,
    467321676092,
    472410475501,
    477554688303,
    482754917909,
    488011774303,
    493325874110,
    498697840670,
    504128304111,
    509617901421,
    515167276526,
    520777080365,
    526447970962,
    532180613509,
    537975680441,
    543833851514,
];

#[inline(never)]
fn exponential(x: f32) -> f32 {
    let u = x.to_bits();
    let e = (u >> 23) & 255;
    if e < 102 {
        return 1.0;
    }
    if e >= 133 {
        return slow_exp(x);
    }
    // e in 102..133 implies 2^-25 <= abs(x) < 64. The binary32
    // significand shifts into Q48 without losing a single bit.
    const STEP: u64 = 3048493539143;
    let x48 = (((u & 0x7fffff) | 0x800000) as u64) << (e - 102);
    let k = ((x48 + STEP / 2) / STEP) as i64;
    let rem = x48 as i64 - k * (STEP as i64);
    let (n, r) = if u >> 31 == 0 {
        (k, rem >> 10)
    } else {
        (-k, (-rem) >> 10)
    };
    // |r| <= 1,488,522,237 (within 1.50e9). Powers use Q38.
    let square = (r * r) >> 38;
    let cube = (square * r) >> 38;
    let fourth = (cube * r) >> 38;
    let p = r + (square >> 1) + cube / 6 + fourth / 24;
    let a = EXP2_Q38[(n & 63) as usize];
    // |p| < 1.51e9. Discarding 7 low bits of a before
    // multiplication keeps this in signed 64-bit arithmetic.
    let mut y = a + (((a >> 7) * p) >> 31);
    let mut exponent = (n >> 6) + 126;
    if y < (1 << 38) {
        y <<= 1;
        exponent -= 1;
    }
    // Error, including reduction and normalization, is below 64 Q38
    // units. Stay with the original implementation near a tie.
    if ((y & 32767) - 16384).unsigned_abs() <= 64 {
        return slow_exp(x);
    }
    f32::from_bits(((exponent as u32) << 23) + (((y + 16384) >> 15) as u32))
}

// Exact binary32 division for normal inputs producing a normal result.
// A tie would imply (2*quotient+1)*divisor is divisible by 2^24.
// The divisor is positive and strictly smaller than that.
#[inline(always)]
fn fd(a: f32, b: f32) -> f32 {
    let x = a.to_bits();
    let y = b.to_bits();
    let ex = (x >> 23) & 255;
    let ey = (y >> 23) & 255;
    if ex.wrapping_sub(1) >= 254 || ey.wrapping_sub(1) >= 254 {
        return a / b;
    }
    let m = ((x & 0x7fffff) | 0x800000) as u64;
    let d = ((y & 0x7fffff) | 0x800000) as u64;
    let shift = (m < d) as u32;
    let e = (ex + 126).wrapping_sub(ey + shift);
    if e >= 253 {
        return a / b;
    }
    let t = m << (23 + shift);
    let q = t / d;
    let bit = ((t - q * d) * 2 > d) as u32;
    f32::from_bits(((x ^ y) & 0x80000000) + (e << 23) + q as u32 + bit)
}
