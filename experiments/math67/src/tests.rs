//! These checks exercise native arithmetic and scheduling. Signed program
//! execution and model-specific results are verified separately.
use super::*;

thread_local! {
    static RETURNED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[no_mangle]
unsafe extern "C" fn sol_set_return_data(data: *const u8, length: u64) {
    RETURNED.with(|v| *v.borrow_mut() = slice::from_raw_parts(data, length as usize).to_vec());
}

fn sample(seed: usize) -> f32 {
    let a = ((seed as u32).wrapping_mul(2_654_435_761) >> 11) as i32;
    (a - 1_048_576) as f32 / 524_288.0
}

fn slot(pos: usize) -> Job {
    // Job consists entirely of integer and floating-point fields.
    let mut j = unsafe { core::mem::zeroed::<Job>() };
    j.pos = pos as u32;
    for i in 0..D {
        j.q[i] = sample(i + 171 * pos);
    }
    for i in 0..KV {
        j.kv.keys[i] = sample(3571 + i * 347 + 31 * pos);
        j.kv.values[i] = sample(109 + i * 53 + 131 * pos);
    }
    j
}

// Compare against a contiguous causal history with no prefix split. Retain
// the original four-lane dot-product order so the comparison can be bitwise.
fn reference(j: &Job, all: &[Job]) -> [f32; D] {
    let mut out = [0.0; D];
    for head in 0..12 {
        let offset = 128 * (head / 6);
        let mut logits = Vec::new();
        for pos in all {
            let mut accum = [0.0f32; 4];
            for k in 0..128 {
                accum[k % 4] += j.q[head * 128 + k] * pos.kv.keys[offset + k];
            }
            logits.push(accum.into_iter().sum::<f32>() * 0.0883883476483);
        }
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<_> = logits.iter().map(|v| exponential(*v - peak)).collect();
        let inverse = 1.0f32 / weights.iter().sum::<f32>();
        for k in 0..128 {
            let mut z = 0f32;
            for (value, pos) in weights.iter().zip(all) {
                z += value * pos.kv.values[offset + k];
            }
            out[head * 128 + k] = z * inverse;
        }
    }
    out
}

#[test]
fn split_and_restored_attention_match_full_prefix() {
    let all: Vec<_> = (0..POSITIONS).map(slot).collect();
    let prior: Vec<_> = (0..POSITIONS).map(|i| slot(i).kv).collect();
    let mut cases = 0;
    for abs in 0..POSITIONS {
        let expected = reference(&all[abs], &all[..=abs]).map(f32::to_bits);
        for old in (abs + 1).saturating_sub(MAX)..=abs {
            let mut lane = slot(abs);
            lane.y.fill(f32::NAN);
            let mut partial = Partial {
                logits: [f32::NAN; POSITIONS],
                peak: f32::NAN,
                inverse: f32::NAN,
            };
            for head in (0..12).step_by(2) {
                for frame in 0..frames_per_pair(abs) {
                    attention_frame(
                        &mut lane,
                        &prior[..old],
                        &all[old..abs],
                        &mut partial,
                        head,
                        frame,
                    );
                }
            }
            assert_eq!(
                lane.y.map(f32::to_bits),
                expected,
                "abs={abs} previous={old}"
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 1260);
}

#[test]
fn rotary_offsets_cover_sixty_four_absolute_positions() {
    let ratio = 1e6_f64.powf(-2.0 / 128.0) as f32;
    for pos in 0..POSITIONS {
        let mut angle = 1.0f32;
        for k in 0..64 {
            let phase = (pos as f32 * angle) as f64;
            assert_eq!(constant(ROT, pos * 128 + k), phase.cos() as f32);
            assert_eq!(constant(ROT, pos * 128 + 64 + k), phase.sin() as f32);
            angle *= ratio;
        }
    }
}

fn header() -> Header {
    let mut h = unsafe { core::mem::zeroed::<Header>() };
    h.cap = MAX as u32;
    h
}

fn input(mode: u8, ids: &[u32]) -> Vec<u8> {
    let mut bytes = vec![mode];
    for id in ids {
        bytes.extend(id.to_le_bytes());
    }
    bytes
}

#[test]
fn chain_prefill_and_predictions_without_dropping_or_repeating_a_winner() {
    let mut h = header();
    let mut expected = Vec::new();
    // Synthetic IDs exercise state transitions without assuming model output.
    for (pass, (mode, users)) in [
        (PREFILL, 8usize),
        (PREFILL, 8),
        (PREDICT, 1),
        (PREDICT, 0),
        (PREFILL, 7),
        (PREFILL, 8),
        (PREDICT, 3),
        (PREDICT, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let supplied: Vec<_> = (0..users).map(|i| (100 * pass + i) as u32).collect();
        let old = expected.len();
        if pass > 0 {
            h.done = 1;
            h.cursor = h.end;
            h.best = 3000 + pass as u32;
        }
        if matches!(pass, 3 | 4 | 7) {
            expected.push(h.best);
        }
        expected.extend(&supplied);
        assert_eq!(begin(&mut h, &input(mode, &supplied), pass > 0), 0);
        let n = expected.len() - old;
        assert_eq!(h.previous as usize, old);
        assert_eq!(h.n as usize, n);
        assert_eq!(&h.ids[..expected.len()], expected.as_slice());
        assert_eq!(h.mode, mode);
        let off = 36 * (n - 1);
        RETURNED.with(|v| assert_eq!(&v.borrow()[..], &ROOTS[off..off + 32]));
        let mut frames = n + u32at(ROOTS, off + 32) + old * 28;
        for pos in old..old + n {
            let extra = match pos {
                0..=11 => 0,
                12..=23 => 1,
                24..=39 => 3,
                40..=63 => 7,
                _ => unreachable!(),
            };
            frames += extra * 6 * 28;
        }
        if mode == PREFILL {
            frames -= 50648
        }
        assert_eq!((h.end - h.cursor) as usize, frames);
    }
}

#[test]
fn prefill_and_predict_match_until_the_output_boundary() {
    for previous in 0..64 {
        for n in 1..=(64 - previous).min(MAX) {
            let mut full = header();
            let mut prefill = header();
            for h in [&mut full, &mut prefill] {
                h.n = previous as u32;
                h.done = 1;
                h.mode = PREFILL;
            }
            assert_eq!(
                begin(&mut full, &input(PREDICT, &vec![7; n]), previous > 0),
                0
            );
            let result = begin(&mut prefill, &input(PREFILL, &vec![7; n]), previous > 0);
            if previous + n == 64 {
                assert_eq!(result, 22);
            } else {
                assert_eq!(result, 0);
                assert_eq!(full.next, prefill.next);
                assert_eq!(full.end - prefill.end, 50648);
                assert_eq!(full.ids, prefill.ids);
            }
        }
    }
}

#[test]
fn reject_incomplete_invalid_and_out_of_capacity_requests() {
    let mut h = header();
    assert_eq!(begin(&mut h, &[], false), 20);
    assert_eq!(begin(&mut h, &input(2, &[1]), false), 20);
    assert_eq!(begin(&mut h, &input(PREFILL, &[151936]), false), 23);
    assert_eq!(begin(&mut h, &input(PREDICT, &[]), false), 24);
    assert_eq!(begin(&mut h, &input(PREFILL, &[1; MAX + 1]), false), 20);
    assert_eq!(begin(&mut h, &input(PREFILL, &[1; 8]), false), 0);
    assert_eq!(begin(&mut h, &input(PREDICT, &[9]), true), 21);
    h.done = 1;
    assert_eq!(begin(&mut h, &input(PREDICT, &[]), true), 24);
    assert_eq!(begin(&mut h, &input(PREDICT, &[9]), true), 0);
    h.done = 1;
    assert_eq!(begin(&mut h, &input(PREFILL, &[7; MAX]), true), 22);
}

// The scalar oracle deliberately reads one nibble or 6-bit value at a time.
// It shares the layout helpers with the decoder but never uses packed limbs.
fn scalar4(row: &[u8; 144], act: &Act) -> f32 {
    let mut weighted = 0i32;
    let mut offset = 0i32;
    for (i, &v) in act.a.iter().enumerate() {
        let byte = row[16 + i / 64 * 32 + i % 32];
        let quant = if i % 64 < 32 { byte & 15 } else { byte >> 4 };
        weighted += quant as i32 * v as i32 * sc(row, i / 32);
        offset += v as i32 * mn(row, i / 32);
    }
    (half(u16at(row, 0)) * act.scale) * weighted as f32
        - (half(u16at(row, 2)) * act.scale) * offset as f32
}

fn scalar6(row: &[u8; 210], act: &Act) -> f32 {
    let mut sum = 0i32;
    for (i, &v) in act.a.iter().enumerate() {
        let byte = row[i / 128 * 64 + i % 64];
        let low = if i % 128 < 64 { byte & 15 } else { byte >> 4 };
        let high = (row[128 + i / 128 * 32 + i % 32] >> (2 * (i % 128 / 32))) & 3;
        let quant = (low | (high << 4)) as i32 - 32;
        sum += quant * v as i32 * row[192 + i / 16] as i8 as i32;
    }
    (half(u16at(row, 208)) * act.scale) * sum as f32
}

#[test]
fn packed_q4_and_q6_match_scalar_decoding() {
    let mut seed = 0x327cdfa24131d122u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32
    };
    for case in 0..4096 {
        let mut q4: [u8; 144] = std::array::from_fn(|_| next() as u8);
        let mut q6: [u8; 210] = std::array::from_fn(|_| next() as u8);
        if case < 12 {
            let value = [0, 255, 85, 170][case % 4];
            q4[16..].fill(value);
            q6[..192].fill(value);
        }
        // Keep the row scales finite while testing both signs.
        q4[1] &= 0xfb;
        q4[3] &= 0xfb;
        q6[209] &= 0xfb;
        let a = Act {
            scale: f32::from_bits((next() & 0x807fffff) | (119 << 23)),
            a: std::array::from_fn(|_| match case {
                0..=3 => -127,
                4..=7 => 127,
                8..=11 => 0,
                _ => ((next() % 255) as i32 - 127) as i8,
            }),
        };
        let mut packed = Packed {
            lanes: [0; 64],
            centers: [0; 8],
        };
        prepare_dot(&mut packed, &a.a);
        assert_eq!(
            dot4(&q4, &a, &packed).to_bits(),
            scalar4(&q4, &a).to_bits(),
            "Q4 case {case}"
        );
        assert_eq!(
            dot6(&q6, &a, &packed).to_bits(),
            scalar6(&q6, &a).to_bits(),
            "Q6 case {case}"
        );
    }
}

#[test]
fn scale_sum_preserves_binary32_rounding_and_fallback() {
    let edges = [
        0,
        1,
        2,
        127,
        128,
        255,
        256,
        65535,
        65536,
        (1 << 23) - 1,
        1 << 23,
        (1 << 24) - 1,
        1 << 24,
        (1 << 24) + 1,
        i32::MAX,
    ];
    for power in 0..512u32 {
        for significand in [0, 1, 0x3fffff, 0x400000, 0x400001, 0x7fffff] {
            let x = f32::from_bits((power << 23) | significand);
            for n in edges {
                for sum in [n, -n] {
                    let got = scale_sum(x, sum);
                    let expected = x * sum as f32;
                    assert!(
                        got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan()
                    );
                }
            }
        }
    }
}
