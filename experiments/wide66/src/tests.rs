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
                0..=9 => 0,
                10..=15 => 1,
                16..=31 => 7,
                32..=47 => 11,
                48..=63 => 15,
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
