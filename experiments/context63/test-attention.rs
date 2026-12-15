//! Host-side numerical checks. No transaction runtime or key material.
#![allow(dead_code)]
use core::mem::size_of;

const ROT: &[u8; 8192] = include_bytes!("generated/rotary.bin");

// The pure attention path does not call a Solana syscall.
unsafe fn sol_sha256(_: *const u8, _: u64, _: *mut u8) -> u64 {
    unreachable!()
}
include!("src/kernel.rs");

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
            let width = if abs < 10 { 2 } else { 1 };
            for head in (0..12).step_by(width) {
                attention_range(&mut lane, &prior[..old], &all[old..abs], head, width);
            }
            assert_eq!(
                lane.y.map(f32::to_bits),
                expected,
                "abs={abs} previous={old}"
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 100);
}

#[test]
fn rotary_offsets_cover_sixteen_absolute_positions() {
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
