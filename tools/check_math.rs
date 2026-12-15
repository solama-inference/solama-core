include!("../program/src/fast.rs");

#[inline(never)]
fn check(x: u32, y: u32) {
    let (a, b) = (f32::from_bits(x), f32::from_bits(y));
    let mul = fm(a, b);
    let add = fa(a, b);
    // NaN payload propagation is platform dependent. Signed zeros, infinities
    // and every non-NaN result must match bit for bit.
    assert!(
        mul.to_bits() == (a * b).to_bits() || (mul.is_nan() && (a * b).is_nan()),
        "fm({x:08x},{y:08x}) got {:08x} expected {:08x}",
        mul.to_bits(),
        (a * b).to_bits()
    );
    assert!(
        add.to_bits() == (a + b).to_bits() || (add.is_nan() && (a + b).is_nan()),
        "fa({x:08x},{y:08x}) got {:08x} expected {:08x}",
        add.to_bits(),
        (a + b).to_bits()
    );
}

fn main() {
    let mut count = 0u64;
    // All exponent pairs. Include normalized endpoints and the values adjacent
    // to half-way mantissas with both signs and orders.
    let edges = [0, 1, 2, 0x3fffff, 0x400000, 0x400001, 0x7ffffe, 0x7fffff];
    for e in 0..512 {
        for f in 0..512 {
            for x in edges {
                for y in edges {
                    check((e << 23) | x, (f << 23) | y);
                    count += 1;
                }
            }
        }
    }
    let mut seed = 0x6da1_e55a_8372_de19u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32
    };
    for _ in 0..10_000_000 {
        let (x, y) = (rand(), rand());
        check(x, y);
        let norm = |z: u32| (z & 0x807f_ffff) | ((96 + ((z >> 23) & 63)) << 23);
        let (u, v) = (norm(x), norm(y));
        check(u, v);
        // Nearby operands of opposite sign exercise partial cancellation.
        check(u, (u ^ 0x8000_0000).wrapping_add(y & 0x007f_ffff));
        // Subtracting near half a spacing below a power of two tests gaps 24..26.
        check(
            u & 0xff80_0000,
            ((u & 0xff80_0000) ^ 0x8000_0000) - ((24 + rand() % 3) << 23) + (y & 0x7f_ffff),
        );
        count += 4;
    }
    println!("{count} input pairs passed for fm and fa.");
}
