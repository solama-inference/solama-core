// exp evaluated in binary64 on [-ln(2)/2,ln(2)/2] before rounding to f32.
#[inline(never)]
fn slow_exp(x: f32) -> f32 {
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
