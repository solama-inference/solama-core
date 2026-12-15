// Exact binary32 fast paths for the sBPF decoder. Rust's standard float
// operations handle values outside the ordinary transformer range.

/// Multiply within a range where both operands and the product are normal.
/// The exact product of two 24-bit significands fits in 48 bits.
#[inline(always)]
fn fm(a: f32, b: f32) -> f32 {
    let x = a.to_bits() as u64;
    let y = b.to_bits() as u64;
    let ex = x & 0x7f80_0000;
    let ey = y & 0x7f80_0000;
    // Biased exponents in 64..=190 give a product exponent in 1..=254.
    if ex.wrapping_sub(0x2000_0000) > 0x3f00_0000 || ey.wrapping_sub(0x2000_0000) > 0x3f00_0000 {
        return a * b;
    }
    let mut p = ((x & 0x7f_ffff) | 0x80_0000) * ((y & 0x7f_ffff) | 0x80_0000);
    // The final addition puts the implicit leading bit back into the exponent.
    let mut base = ((x ^ y) & 0x8000_0000) | (ex + ey - 0x4000_0000);
    if p < (1 << 47) {
        p <<= 1;
    } else {
        base += 0x80_0000;
    }
    // Add half an ulp minus one, plus the low retained bit for ties to even.
    let rounded = (p + 0x7f_ffff + ((p >> 24) & 1)) >> 24;
    f32::from_bits((base + rounded) as u32)
}

/// Add using a fixed-point representation with 26 guard bits. Large exponent
/// gaps cannot move the larger operand even at a power-of-two bin boundary.
#[inline(always)]
fn fa(a: f32, b: f32) -> f32 {
    let mut x = a.to_bits() as u64;
    let mut y = b.to_bits() as u64;
    if (x & 0x7fff_ffff) < (y & 0x7fff_ffff) {
        core::mem::swap(&mut x, &mut y);
    }
    let ex = x & 0x7f80_0000;
    let ey = y & 0x7f80_0000;
    if ex.wrapping_sub(0x0100_0000) > 0x7d80_0000 || ey == 0 {
        return a + b;
    }
    let gap = (ex - ey) >> 23;
    if gap > 25 {
        return f32::from_bits(x as u32);
    }
    let large = ((x & 0x7f_ffff) | 0x80_0000) << 26;
    let small = ((y & 0x7f_ffff) | 0x80_0000) << (26 - gap);
    let mut base = (x & 0xff80_0000) - 0x80_0000;
    let mut m;
    if (x ^ y) & 0x8000_0000 == 0 {
        m = large + small;
        if m >= (1 << 50) {
            m >>= 1; // The low bit is zero, since gap <= 25.
            base += 0x80_0000;
        }
    } else {
        m = large - small;
        if m < (1 << 48) {
            // Severe cancellation or exact zero.
            return a + b;
        }
        if m < (1 << 49) {
            m <<= 1;
            base -= 0x80_0000;
        }
    }
    let rounded = (m + 0x1ff_ffff + ((m >> 26) & 1)) >> 26;
    f32::from_bits((base + rounded) as u32)
}
