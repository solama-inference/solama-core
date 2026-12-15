#![cfg_attr(not(test), no_std)]
// CORE 64. Independent causal sessions share one authenticated weight sweep.
// Each session has its own rotary positions, attention history and vocabulary.
use core::{mem::size_of, ptr, slice};
use solana_define_syscall::definitions::{sol_set_return_data, sol_sha256};
#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
const TAG: [u8; 8] = *b"SLMA0064";
const ROT: &[u8; 8192] = include_bytes!("../generated/rotary.bin");
const EMB: &[u8; 32] = include_bytes!("../generated/embedding.bin");
const ROOTS: &[u8; 288] = include_bytes!("../generated/roots.bin");
const HEAD: usize = 1024;
const PARAMS: usize = 20480;
const JOBS: usize = HEAD + PARAMS;
const BASE: usize = JOBS + size_of::<Cache>();
const SPLIT_AT: usize = 10;
const WIRE: usize = 3840;
const WINDOW: usize = 128;
include!("../../context63/src/kernel.rs");
include!("../../context63/linear.rs");

#[repr(C)]
struct Header {
    tag: [u8; 8],
    owner: [u8; 32],
    next: [u8; 32],
    cursor: u32,
    end: u32,
    seen: u32,
    best: u32,
    bits: u32,
    done: u32,
    n: u32,
    cap: u32,
    window: u32,
    first: u32,
    ids: [u32; POSITIONS],
    previous: u32,
    sessions: u32,
    winners: [u32; MAX],
    scores: [u32; MAX],
    session: [u8; POSITIONS],
    position: [u8; POSITIONS],
    source: [u8; POSITIONS],
    // Exclusive end offsets for the new lanes and restored KV per session.
    // Index zero is the start of the first session.
    lanes: [u8; MAX + 1],
    history: [u8; MAX + 1],
    pending: u8,
    restore: u8,
    layer: u8,
    head: u8,
    lane: u8,
    last: u8,
    lengths: [u16; WINDOW],
}
const _: () = {
    assert!(size_of::<Header>() <= HEAD && size_of::<Job>() == 28400);
    assert!(core::mem::offset_of!(Header, ids) == 112);
    assert!(core::mem::offset_of!(Header, previous) == 176);
    assert!(core::mem::offset_of!(Header, sessions) == 180);
    assert!(core::mem::offset_of!(Header, winners) == 184);
    assert!(core::mem::offset_of!(Header, scores) == 216);
    assert!(core::mem::offset_of!(Header, session) == 248);
    assert!(core::mem::offset_of!(Header, position) == 264);
    assert!(core::mem::offset_of!(Header, source) == 280);
    assert!(core::mem::offset_of!(Job, kv) == 18448);
    assert!(size_of::<Pair>() == 2048 && size_of::<Cache>() == 45056);
    assert!(BASE == 66560);
};
fn emit(b: &[u8]) -> u64 {
    unsafe { sol_set_return_data(b.as_ptr(), b.len() as u64) };
    0
}

#[inline(never)]
fn verify_embedding(id: u32, b: &[u8]) -> bool {
    if b.len() != 1440 {
        return false;
    }
    let mut row = [0u8; 868];
    row[..4].copy_from_slice(&id.to_le_bytes());
    row[4..].copy_from_slice(&b[..864]);
    let mut hash = digest(&row);
    for (i, sibling) in b[864..].chunks_exact(32).enumerate() {
        let mut pair = [1; 65];
        if (id >> i) & 1 == 0 {
            pair[1..33].copy_from_slice(&hash);
            pair[33..].copy_from_slice(sibling);
        } else {
            pair[1..33].copy_from_slice(sibling);
            pair[33..].copy_from_slice(&hash);
        }
        hash = digest(&pair);
    }
    &hash == EMB
}

#[inline(never)]
fn begin(h: &mut Header, input: &[u8], continuation: bool) -> u64 {
    let sessions = h.sessions as usize;
    if sessions == 0 || sessions > MAX || input.len() < sessions {
        return 20;
    }
    let (lengths, input) = input.split_at(sessions);
    let users = lengths.iter().map(|&x| x as usize).sum::<usize>();
    if users > MAX || input.len() != 4 * users || (!continuation && lengths.contains(&0)) {
        return 20;
    }
    if continuation && h.done != 1 {
        return 21;
    }
    let previous = if continuation {
        h.previous as usize + h.n as usize
    } else {
        0
    };
    let n = users + if continuation { sessions } else { 0 };
    if n > h.cap as usize || previous + n > POSITIONS {
        return 22;
    }
    if n == 0 || n > MAX {
        return 24;
    }
    // Keep commitments in insertion order. At restore, scatter authenticated
    // pairs into contiguous chronological slices for the individual sessions.
    h.history.fill(0);
    for &s in &h.session[..previous] {
        h.history[s as usize + 1] += 1;
    }
    let mut cursor = 0;
    let mut lane = 0;
    let mut split = 0;
    h.lanes[0] = 0;
    for s in 0..sessions {
        let old = h.history[s + 1] as usize;
        h.history[s + 1] += h.history[s];
        for local in 0..lengths[s] as usize + usize::from(continuation) {
            let generated = continuation && local == 0;
            let id = if generated {
                h.winners[s]
            } else {
                let id = u32at(input, cursor) as u32;
                cursor += 4;
                id
            };
            if id >= 151936 {
                return 23;
            }
            let t = previous + lane;
            h.ids[t] = id;
            h.session[t] = s as u8;
            h.position[t] = (old + local) as u8;
            h.source[t] = u8::from(generated);
            split += usize::from(old + local >= SPLIT_AT);
            lane += 1;
        }
        h.lanes[s + 1] = lane as u8;
    }
    let off = (n - 1) * 36;
    let steps = u32at(ROOTS, off + 32);
    if steps == 0 || steps > 500_000 {
        return 25;
    }
    h.next.copy_from_slice(&ROOTS[off..off + 32]);
    h.n = n as u32;
    h.previous = previous as u32;
    h.first = h.cursor;
    // Each extra session normalizes its final hidden state in a separate frame.
    let extras = LAYERS * (previous + 6 * split) + sessions - 1;
    h.end = h.first + h.n + (steps + extras) as u32;
    h.seen = 0;
    h.best = 0;
    h.bits = 0;
    h.done = 0;
    h.pending = 0;
    h.winners.fill(0);
    h.scores.fill(0);
    h.restore = 0;
    h.head = 0;
    h.lengths.fill(0);
    emit(&h.next)
}

// Each record binds the token to its owning session and its origin. Repeated
// user IDs cannot stand in for an automatically consumed model prediction.
#[inline(never)]
fn commitment(h: &Header) -> [u8; 32] {
    let mut data = [0u8; 9 + 6 * POSITIONS];
    data[..8].copy_from_slice(&TAG);
    data[8] = h.sessions as u8;
    let mut at = 9;
    for t in 0..(h.previous + h.n) as usize {
        data[at] = h.session[t];
        data[at + 1] = h.source[t];
        data[at + 2..at + 6].copy_from_slice(&h.ids[t].to_le_bytes());
        at += 6;
    }
    digest(&data[..at])
}

#[inline(never)]
fn normalize(j: &mut Job, params: &[u8]) {
    rms(j, 0, D);
    for k in 0..6 {
        pack(j, 2, k, params);
    }
}

#[inline(never)]
fn project(
    h: &mut Header,
    jobs: &mut [Job],
    lo: usize,
    count: usize,
    weights: &[u8],
    end: bool,
    out: &mut [u8],
) -> usize {
    if count == 0
        || count > 3
        || lo != h.seen as usize
        || weights.len() != 1260 * count
        || lo + count > 151936
        || end != (lo + count == 151936)
    {
        return 0;
    }
    let size = 16 + 4 * count;
    for s in 0..h.sessions as usize {
        let j = &mut jobs[h.lanes[s + 1] as usize - 1];
        let row = &mut out[s * size..(s + 1) * size];
        linear(j, 22, weights, 0, count, 210);
        for i in 0..count {
            let score = j.y[i];
            if !score.is_finite() {
                return 0;
            }
            if lo + i == 0 || score > f32::from_bits(h.scores[s]) {
                h.winners[s] = (lo + i) as u32;
                h.scores[s] = score.to_bits();
            }
            row[16 + i * 4..20 + i * 4].copy_from_slice(&score.to_bits().to_le_bytes());
        }
        row[..4].copy_from_slice(&(s as u32).to_le_bytes());
        row[4..8].copy_from_slice(&(lo as u32).to_le_bytes());
        row[8..12].copy_from_slice(&h.winners[s].to_le_bytes());
        row[12..16].copy_from_slice(&h.scores[s].to_le_bytes());
    }
    h.seen += count as u32;
    size * h.sessions as usize
}

// Both heads of a split record use the same isolated causal slices.
#[inline(always)]
fn attend(h: &Header, cache: &Cache, before: &[Job], j: &mut Job, lo: usize, count: usize) {
    let s = h.session[h.previous as usize + before.len()] as usize;
    attention_range(
        j,
        &cache.prefix[h.history[s] as usize..h.history[s + 1] as usize],
        &before[h.lanes[s] as usize..],
        lo,
        count,
    );
}

#[inline(never)]
fn dispatch(
    h: &mut Header,
    params: &mut [u8],
    jobs: &mut [Job],
    cache: &mut Cache,
    p: &[u8],
) -> u64 {
    let index = (h.cursor - h.first) as usize;
    let n = h.n as usize;
    let previous = h.previous as usize;
    let mut out = [0u8; 288];
    out[..4].copy_from_slice(&h.cursor.to_le_bytes());
    let mut size = 8;
    if h.restore > 0 {
        let t = previous - h.restore as usize;
        // The caller cannot choose which layer or token is being restored.
        if p.len() != 2 + size_of::<Pair>() || &p[..2] != b"KV" {
            return 50;
        }
        let kv = &p[2..];
        if digest(kv) != cache.hashes[h.layer as usize][t] {
            return 51;
        }
        let slot = h.history[h.session[t] as usize] as usize + h.position[t] as usize;
        // Pair contains only contiguous f32 values. Never cast unaligned
        // instruction data to f32; move its bytes into aligned account storage.
        unsafe {
            ptr::copy_nonoverlapping(
                kv.as_ptr(),
                ptr::addr_of_mut!(cache.prefix[slot]).cast::<u8>(),
                kv.len(),
            );
        }
        h.restore -= 1;
        out[4..8].copy_from_slice(&[h.layer, 23, t as u8, 0]);
    } else if h.head != 0 {
        if p != b"ATT" {
            return 52;
        }
        let (before, after) = jobs.split_at_mut(h.lane as usize);
        let j = &mut after[0];
        attend(h, cache, before, j, h.head as usize, 1);
        out[4..8].copy_from_slice(&[h.layer, 9, h.lane, h.last]);
        if h.last != 0 {
            out[8..40].copy_from_slice(&checkpoint(j, 9));
            size = 40;
        }
        h.head = 0;
    } else if index < n {
        if !verify_embedding(h.ids[previous + index], p) {
            return 31;
        }
        let j = &mut jobs[index];
        j.pos = h.position[previous + index] as u32;
        embed(j, &p[..864], 0, 6);
        out[4..8].copy_from_slice(&[255, 0, index as u8, 1]);
        out[8..40].copy_from_slice(&checkpoint(j, 0));
        size = 40;
    } else if h.pending != 0 {
        if p != b"RMS" {
            return 39;
        }
        let session = h.sessions as usize - h.pending as usize;
        let lane = h.lanes[session + 1] - 1;
        normalize(&mut jobs[lane as usize], params);
        h.pending -= 1;
        out[4..8].copy_from_slice(&[28, 24, lane, 1]);
    } else {
        if p.len() < 44 || digest(p) != h.next {
            return 32;
        }
        let l = p[32];
        let stage = p[33];
        let unit = p[34] as usize;
        let last = p[35] == 1;
        let lo = u32at(p, 36);
        let count = u16at(p, 40);
        let t = u16at(p, 42);
        let weights = &p[44..];
        if t >= n || count == 0 {
            return 33;
        }
        out[4..8].copy_from_slice(&[l, stage, t as u8, p[35]]);
        match stage {
            0 | 21 => {
                if count != weights.len() || lo + count > PARAMS {
                    return 34;
                }
                params[lo..lo + count].copy_from_slice(weights);
                if stage == 21 && last {
                    normalize(&mut jobs[h.lanes[1] as usize - 1], params);
                    h.pending = (h.sessions - 1) as u8;
                }
            }
            3 | 4 | 5 | 11 | 15 | 16 | 19 => {
                for j in &mut jobs[..n] {
                    linear_slice(j, stage, weights, lo, count, unit);
                    if last && stage != 15 && stage != 16 {
                        out[size..size + 32].copy_from_slice(&checkpoint(j, stage));
                        size += 32;
                    }
                }
            }
            22 => {
                let k = project(h, jobs, lo, count, weights, last, &mut out[8..]);
                if k == 0 {
                    return 35;
                }
                size += k;
            }
            1..=20 => {
                let (before, after) = jobs.split_at_mut(t);
                let j = &mut after[0];
                if stage == 9 {
                    if count != 2 || lo > 10 || lo % 2 != 0 {
                        return 53;
                    }
                    let split = j.pos as usize >= SPLIT_AT;
                    attend(h, cache, before, j, lo, if split { 1 } else { count });
                    if split {
                        h.layer = l;
                        h.lane = t as u8;
                        h.head = (lo + 1) as u8;
                        h.last = u8::from(last);
                        out[7] = 0;
                    }
                } else if stage == 17 {
                    if count != 256 || lo >= 35 {
                        return 38;
                    }
                    fuse(j);
                } else {
                    apply(j, stage, lo, count, weights, params, unit);
                }
                if stage == 8 && last {
                    // K already includes its bias and session-local rotation.
                    // V now includes its bias. The pair can be exported until
                    // the next layer overwrites the local lane.
                    cache.hashes[l as usize][previous + t] = digest(slice::from_ref(&j.kv));
                    if t + 1 == n {
                        h.layer = l;
                        h.restore = h.previous as u8;
                    }
                }
                if last && stage != 17 && h.head == 0 {
                    out[8..40].copy_from_slice(&checkpoint(j, stage));
                    size = 40;
                }
            }
            _ => return 36,
        }
        h.next.copy_from_slice(&p[..32]);
    }
    h.cursor += 1;
    if h.cursor == h.end {
        if h.next != [0; 32] || h.seen != 151936 || h.head != 0 || h.restore != 0 || h.pending != 0
        {
            return 37;
        }
        h.best = h.winners[0];
        h.bits = h.scores[0];
        h.done = 1;
    }
    out[size] = 1; // Preserve trailing zeros in RPC return data.
    emit(&out[..size + 1])
}

#[inline(never)]
fn queue(
    h: &mut Header,
    params: &mut [u8],
    jobs: &mut [Job],
    storage: &mut [u8],
    ix: &[u8],
) -> u64 {
    if h.done != 0 || ix.len() < 5 {
        return 40;
    }
    let idx = u32at(ix, 1) as u32;
    if idx < h.cursor || idx >= h.end || idx - h.cursor >= h.window {
        return 41;
    }
    let (raw, slots) = storage.split_at_mut(size_of::<Cache>());
    // The entrypoint checks the exact account length and each preceding
    // region has an eight-byte aligned size.
    let cache = unsafe { &mut *raw.as_mut_ptr().cast::<Cache>() };
    if ix[0] == 1 {
        let p = &ix[5..];
        let k = (idx % h.window) as usize;
        if p.is_empty() || p.len() > WIRE || h.lengths[k] != 0 {
            return 42;
        }
        if idx == h.cursor {
            return dispatch(h, params, jobs, cache, p);
        }
        slots[k * WIRE..k * WIRE + p.len()].copy_from_slice(p);
        h.lengths[k] = p.len() as u16;
    } else if ix[0] == 2 {
        if ix.len() != 5 || idx != h.cursor {
            return 43;
        }
    } else {
        return 44;
    }
    let k = (h.cursor % h.window) as usize;
    let len = h.lengths[k] as usize;
    if len == 0 {
        if ix[0] == 2 {
            return 45;
        }
        return emit(b"QUEUED");
    }
    h.lengths[k] = 0;
    dispatch(h, params, jobs, cache, &slots[k * WIRE..k * WIRE + len])
}

unsafe fn key(p: *const u8) -> [u8; 32] {
    p.cast::<[u8; 32]>().read_unaligned()
}
unsafe fn num(p: *const u8) -> u64 {
    p.cast::<u64>().read_unaligned()
}
#[no_mangle]
pub unsafe extern "C" fn entrypoint(p: *mut u8) -> u64 {
    if num(p) != 2 {
        return 1;
    }
    let job = p.add(8);
    let size = num(job.add(80)) as usize;
    if *job != 255
        || *job.add(2) != 1
        || *job.add(3) != 0
        || size < BASE + size_of::<Job>()
        || size > BASE + MAX * size_of::<Job>() + WINDOW * WIRE
        || size % 8 != 0
    {
        return 2;
    }
    let who = job.add(96 + size + 10240);
    if *who != 255
        || *who.add(1) != 1
        || *who.add(2) != 1
        || *who.add(3) != 0
        || num(who.add(80)) != 0
    {
        return 3;
    }
    let data = who.add(96 + 10240);
    let len = num(data) as usize;
    if len == 0 || len > WIRE + 5 || key(data.add(8 + len)) != key(job.add(40)) {
        return 4;
    }
    let ix = slice::from_raw_parts(data.add(8), len);
    let owner = key(who.add(8));
    let a = job.add(88);
    let h = &mut *a.cast::<Header>();
    if ix[0] == 0 {
        if *job.add(1) != 1 || h.tag != [0; 8] || h.cursor != 0 || h.n != 0 || len < 9 {
            return 5;
        }
        h.cap = ix[1] as u32;
        h.window = ix[2] as u32;
        h.sessions = ix[3] as u32;
        if h.cap == 0
            || h.cap as usize > MAX
            || h.sessions == 0
            || h.sessions > h.cap
            || h.window == 0
            || h.window as usize > WINDOW
            || size != BASE + h.cap as usize * size_of::<Job>() + h.window as usize * WIRE
        {
            return 6;
        }
        h.owner = owner;
        h.tag = TAG;
        return begin(h, &ix[4..], false);
    }
    if h.tag != TAG
        || owner != h.owner
        || h.cap == 0
        || h.cap as usize > MAX
        || h.n == 0
        || h.n > h.cap
        || h.sessions == 0
        || h.sessions > h.n
        || h.previous as usize + h.n as usize > POSITIONS
        || h.window == 0
        || h.window as usize > WINDOW
        || size != BASE + h.cap as usize * size_of::<Job>() + h.window as usize * WIRE
    {
        return 7;
    }
    if len == 1 && (ix[0] == 3 || ix[0] == 5) {
        let mut out = [0u8; 112];
        let mut n = 5;
        if ix[0] == 3 {
            if h.done != 1 || h.next != [0; 32] || h.seen != 151936 {
                return 8;
            }
            out[..8].copy_from_slice(&TAG);
            out[8..12].copy_from_slice(&h.cursor.to_le_bytes());
            out[12] = h.sessions as u8;
            n = 13;
            for s in 0..h.sessions as usize {
                out[n..n + 4].copy_from_slice(&h.winners[s].to_le_bytes());
                out[n + 4..n + 8].copy_from_slice(&h.scores[s].to_le_bytes());
                n += 8;
            }
            out[n..n + 32].copy_from_slice(&commitment(h));
            n += 32;
        } else {
            if h.done != 0 {
                return 9;
            }
            out[..5].copy_from_slice(b"ABORT");
        }
        let Some(balance) = num(who.add(72)).checked_add(num(job.add(72))) else {
            return 10;
        };
        ptr::write(who.add(72).cast(), balance);
        ptr::write(job.add(72).cast::<u64>(), 0);
        h.tag = [0; 8];
        out[n] = 1;
        return emit(&out[..n + 1]);
    }
    if ix[0] == 4 && len >= 5 && u32at(ix, 1) == h.cursor as usize {
        return begin(h, &ix[5..], true);
    }
    if ix[0] == 6 && len == 5 && u32at(ix, 1) == h.cursor as usize && h.done == 0 {
        h.lengths.fill(0);
        return emit(b"RESET");
    }
    let c = h.cap as usize;
    queue(
        h,
        slice::from_raw_parts_mut(a.add(HEAD), PARAMS),
        slice::from_raw_parts_mut(a.add(JOBS).cast(), c),
        slice::from_raw_parts_mut(
            a.add(JOBS + c * size_of::<Job>()),
            size_of::<Cache>() + h.window as usize * WIRE,
        ),
        ix,
    )
}

#[cfg(test)]
mod tests;
