// Binary32 differential checks. Build with rustc -O -C overflow-checks=yes.
include!("src/nonlinear.rs");
include!("reference_exp.rs");

fn check(a: u32, b: u32) {
    let x = f32::from_bits(a);
    let y = f32::from_bits(b);
    let z = fd(x, y);
    let reference = x / y;
    assert!(
        z.to_bits() == reference.to_bits() || (z.is_nan() && reference.is_nan()),
        "fd({a:08x},{b:08x}) {z:?} != {reference:?}"
    );
}

fn main() {
    let bits = [0, 1, 2, 0x3fffff, 0x400000, 0x400001, 0x7ffffe, 0x7fffff];
    for x in 0..512 {
        for y in 0..512 {
            for a in bits {
                for b in bits {
                    check((x << 23) | a, (y << 23) | b);
                }
            }
        }
    }
    let mut state = 0x11ca03cf83bc822fu64;
    for _ in 0..10_000_000 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        check(state as u32, (state >> 32) as u32);
    }
    println!("26,777,216 division pairs agree.");
    // Test every binary32 input in the full fixed-point reduction domain
    // and the adjacent exponent bins at both boundaries, for both signs.
    let mut count = 0u64;
    for i in (101 << 23)..(134 << 23) {
        for s in [0, 0x80000000u32] {
            let x = f32::from_bits(i | s);
            let a = exponential(x);
            let b = slow_exp(x);
            assert!(a.to_bits() == b.to_bits(), "{x:?} exp {a:?} != {b:?}");
            count += 1;
        }
    }
    println!("{count} exponential input patterns agree.");
}
