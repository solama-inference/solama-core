// Polynomial dot products over four 16-bit limbs. Inputs use the CORE 48 Q8 pack.
// Signed centering lets us accumulate eight Q6 products or thirty-two Q4 products
// before extracting the high coefficient. Those bounds hold for every Q8 value
// in [-127,127]. The lower three coefficients contain at most 3/4 as many terms.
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
        centered::<0x0008000800080008, 0x000f000f000f000f>(q, &p.lanes, 8 * G + 2 * k)
    };
    take_top(
        term(0)
            .wrapping_add(term(1))
            .wrapping_add(term(2))
            .wrapping_add(term(3)),
    )
}

#[inline(never)]
fn dot4(w: &[u8], a: &Act, p: &Packed) -> f32 {
    let p = core::hint::black_box(p);
    let w: &[u8; 144] = w.try_into().unwrap();
    let mut sum = 0i32;
    let mut sub = 0i32;
    macro_rules! group {
        ($g:literal) => {{
            let xs = p.sums[2 * $g] + p.sums[2 * $g + 1];
            sum += (q4_group::<$g>(w, p) + 8 * xs) * sc(w, $g);
            sub += xs * mn(w, $g);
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
        fm(fm(half(u16at(w, 0)), a.scale), sum as f32),
        -fm(fm(half(u16at(w, 2)), a.scale), sub as f32),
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
fn dot6(w: &[u8], a: &Act, p: &Packed) -> f32 {
    let p = core::hint::black_box(p);
    let w: &[u8; 210] = w.try_into().unwrap();
    let mut sum = 0i32;
    macro_rules! group {
        ($g:literal) => {
            sum += q6_group::<$g>(w, p)
        };
    }
    group!(0);
    group!(1);
    group!(2);
    group!(3);
    group!(4);
    group!(5);
    group!(6);
    group!(7);
    group!(8);
    group!(9);
    group!(10);
    group!(11);
    group!(12);
    group!(13);
    group!(14);
    group!(15);
    fm(fm(half(u16at(w, 208)), a.scale), sum as f32)
}
