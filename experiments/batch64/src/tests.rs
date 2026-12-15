//! Native checks for the packing, attention and vocabulary paths.
//! The signed LiteSVM harness separately checks commitments and receipts.
use super::*;

// Capture the schedule root that begin() would return through the runtime.
thread_local! {
    static RETURNED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[no_mangle]
unsafe extern "C" fn sol_set_return_data(data: *const u8, length: u64) {
    RETURNED.with(|v| *v.borrow_mut() = slice::from_raw_parts(data, length as usize).to_vec());
}

fn header(sessions: usize) -> Header {
    // All fields of these repr(C) account structures admit the all-zero value.
    let mut h = unsafe { core::mem::zeroed::<Header>() };
    h.cap = MAX as u32;
    h.sessions = sessions as u32;
    h
}

fn request(lengths: &[u8]) -> Vec<u8> {
    let mut data = lengths.to_vec();
    for k in 0..lengths.iter().sum::<u8>() {
        data.extend((1000 + k as u32).to_le_bytes());
    }
    data
}

fn start(h: &mut Header, lengths: &[u8], continuation: bool) {
    if continuation {
        // Isolate lane assignment from the numerical projection.
        h.done = 1;
        h.cursor = h.end;
        h.winners = std::array::from_fn(|s| 2000 + s as u32);
    }
    assert_eq!(begin(h, &request(lengths), continuation), 0);
    let offset = 36 * (h.n as usize - 1);
    RETURNED.with(|v| assert_eq!(&v.borrow()[..], &ROOTS[offset..offset + 32]));
    let (mut lane, mut user, mut split) = (0, 0, 0);
    for (s, &len) in lengths.iter().enumerate() {
        assert_eq!(h.lanes[s], lane as u8);
        for i in 0..usize::from(continuation) + len as usize {
            let t = h.previous as usize + lane;
            let pos = h.session[..t].iter().filter(|&&x| x as usize == s).count();
            assert_eq!(h.position[t], pos as u8);
            assert_eq!(h.session[t], s as u8);
            split += usize::from(pos >= 10);
            if continuation && i == 0 {
                assert_eq!(h.source[t], 1);
                assert_eq!(h.ids[t], 2000 + s as u32);
            } else {
                assert_eq!(h.source[t], 0);
                assert_eq!(h.ids[t], 1000 + user);
                user += 1;
            }
            lane += 1;
        }
    }
    assert_eq!(lane, h.n as usize);
    assert_eq!(h.lanes[lengths.len()], h.n as u8);
    assert_eq!(h.history[lengths.len()], h.previous as u8);
    assert_eq!(
        (h.end - h.cursor) as usize,
        u32at(ROOTS, offset + 32) + lane + 28 * h.previous as usize + 168 * split + lengths.len()
            - 1
    );
}

// Every nonempty subset of eight possible endpoints represents one batch.
fn partition(mask: u16) -> Vec<u8> {
    let mut previous = 0;
    let mut sizes = Vec::new();
    for i in 1..=MAX {
        if mask & (1 << (i - 1)) != 0 {
            sizes.push((i - previous) as u8);
            previous = i;
        }
    }
    sizes
}

#[test]
fn every_two_pass_partition_retains_session_and_position() {
    let mut checked = 0;
    for a in 1..256u16 {
        for b in 1..256u16 {
            if a.count_ones() != b.count_ones() {
                continue;
            }
            let initial = partition(a);
            let suffix: Vec<_> = partition(b).into_iter().map(|n| n - 1).collect();
            let mut h = header(initial.len());
            start(&mut h, &initial, false);
            start(&mut h, &suffix, true);
            assert_eq!(
                &h.history[..=initial.len()],
                &initial.iter().fold(vec![0u8], |mut ends, n| {
                    ends.push(*ends.last().unwrap() + n);
                    ends
                })
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 12_869);
}

#[test]
fn reject_missing_ids_empty_initial_prompts_and_overflow() {
    let mut h = header(2);
    assert_eq!(begin(&mut h, &[1], false), 20);
    assert_eq!(begin(&mut h, &request(&[1, 0]), false), 20);
    assert_eq!(begin(&mut h, &[1, 1], false), 20);
    assert_eq!(begin(&mut h, &request(&[3, 1]), true), 21);
    let mut bad = request(&[1, 1]);
    bad[2..6].copy_from_slice(&151936u32.to_le_bytes());
    assert_eq!(begin(&mut h, &bad, false), 23);
    start(&mut h, &[4, 4], false);
    h.done = 1;
    assert_eq!(begin(&mut h, &request(&[6, 1]), true), 22);
    start(&mut h, &[6, 0], true);
    h.done = 1;
    assert_eq!(begin(&mut h, &request(&[0, 0]), true), 22);
}

fn state(global: usize, local: usize) -> Job {
    let mut j = unsafe { core::mem::zeroed::<Job>() };
    let sample = |k: usize| {
        let seed = (k + global * 4093) as u32;
        (seed.wrapping_mul(2_654_435_761) >> 10) as f32 * (1.0 / 2097152.0) - 1.0
    };
    j.pos = local as u32;
    j.q = std::array::from_fn(sample);
    j.kv.keys = std::array::from_fn(|k| sample(k + 1701));
    j.kv.values = std::array::from_fn(|k| sample(k + 2023));
    j
}

#[test]
fn batched_attention_matches_separate_causal_runs() {
    // Two previous passes interleave disjoint histories. The last schedule
    // covers split attention in just one session of a two-session batch.
    for (first, second, third) in [
        (&[1, 3, 1][..], &[1, 0, 0][..], &[0, 2, 1][..]),
        (&[7, 1], &[2, 0], &[1, 1]),
        (&[1, 1, 1, 1], &[0, 0, 0, 0], &[1, 0, 1, 2]),
    ] {
        let mut h = header(first.len());
        start(&mut h, first, false);
        start(&mut h, second, true);
        start(&mut h, third, true);
        let old = h.previous as usize;
        let mut cache = unsafe { core::mem::zeroed::<Cache>() };
        let mut slot = 0;
        for s in 0..h.sessions as u8 {
            for t in 0..old {
                if h.session[t] == s {
                    cache.prefix[slot] = state(t, 0).kv;
                    slot += 1;
                }
            }
        }
        let mut jobs: Vec<_> = (old..old + h.n as usize)
            .map(|t| state(t, h.position[t] as usize))
            .collect();
        for (i, t) in (old..old + h.n as usize).enumerate() {
            let history: Vec<_> = (0..t)
                .filter(|&k| h.session[k] == h.session[t])
                .map(|k| state(k, 0))
                .collect();
            let mut single = state(t, history.len());
            attention_range(&mut single, &[], &history, 0, 12);
            let (before, next) = jobs.split_at_mut(i);
            let width = if history.len() >= 10 { 1 } else { 2 };
            for head in (0..12).step_by(width) {
                attend(&h, &cache, before, &mut next[0], head, width);
            }
            assert_eq!(next[0].y.map(f32::to_bits), single.y.map(f32::to_bits));
        }
    }
}

#[test]
fn projection_selects_last_lane_and_returns_one_row_per_session() {
    let mut h = header(3);
    start(&mut h, &[3, 1, 4], false);
    let mut jobs: Vec<_> = (0..8).map(|k| state(k, 0)).collect();
    // Q6 rows with opposite signs and a duplicate row test stable tie breaks.
    let mut page = [0u8; 3780];
    for (i, block) in page.chunks_exact_mut(210).enumerate() {
        block[192..208].fill(if i / 6 == 1 { 255 } else { 1 });
        block[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    for j in &mut jobs {
        j.y = j.q;
        for b in 0..6 {
            pack(j, 10, b, &[]);
        }
    }
    let mut out = [0u8; 288];
    assert_eq!(
        project(&mut h, &mut jobs, 0, 3, &page, false, &mut out),
        3 * 28
    );
    for (s, t) in [2, 3, 7].into_iter().enumerate() {
        let mut single = state(t, 0);
        single.y = single.q;
        for b in 0..6 {
            pack(&mut single, 10, b, &[]);
        }
        linear(&mut single, 22, &page, 0, 3, 210);
        let scores = &single.y[..3];
        assert_ne!(scores[0], 0.0);
        let best = usize::from(scores[1] > scores[0]);
        let row = &out[28 * s..28 * (s + 1)];
        assert_eq!(u32at(row, 0), s);
        assert_eq!(u32at(row, 4), 0);
        assert_eq!(u32at(row, 8), best);
        assert_eq!(u32at(row, 12), scores[best].to_bits() as usize);
        for (k, &score) in scores.iter().enumerate() {
            assert_eq!(u32at(row, 16 + 4 * k), score.to_bits() as usize);
        }
    }
    assert_eq!(project(&mut h, &mut jobs, 0, 3, &page, false, &mut out), 0);
}
