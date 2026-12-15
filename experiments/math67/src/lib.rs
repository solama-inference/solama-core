#![cfg_attr(not(test), no_std)]
// CORE 67. A signed pass consumes a chunk of the prompt or predicts one token.
// A continuation consumes the prior winner exactly once, if one exists.
use core::{mem::size_of, ptr, slice};
use solana_define_syscall::definitions::{sol_set_return_data, sol_sha256};
#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
const TAG: [u8; 8] = *b"SLMA0067";
const ROT: &[u8; 32768] = include_bytes!("../generated/rotary.bin");
const EMB: &[u8; 32] = include_bytes!("../generated/embedding.bin");
const ROOTS: &[u8; 864] = include_bytes!("../generated/roots.bin");
const HEAD: usize = 1024;
const PARAMS: usize = 20480;
const JOBS: usize = HEAD + PARAMS;
const BASE: usize = JOBS + size_of::<Cache>();
const PREDICT: u8 = 0;
const PREFILL: u8 = 1;
// Every CORE 61 schedule has the same two output norm pages and 50,646
// vocabulary pages. This is the authenticated hash of the first norm page.
const OUTPUT_FRAMES: usize = 50648;
const OUTPUT_ROOT: [u8; 32] = [
    0xdf, 0x82, 0x3a, 0x53, 0xe1, 0xc6, 0xaf, 0x18, 0x49, 0x1b, 0xb5, 0x0c, 0xdb, 0xa1, 0x46, 0xc8,
    0x17, 0x25, 0x7d, 0xd3, 0xc9, 0x52, 0xba, 0x95, 0xce, 0x78, 0xb1, 0x4d, 0x0c, 0x77, 0xa3, 0x87,
];
const WIRE: usize = 3840;
const WINDOW: usize = 128;
include!("kernel.rs");
include!("../../chat65/linear.rs");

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
    mode: u8,
    restore: u8,
    layer: u8,
    head: u8,
    lane: u8,
    last: u8,
    frame: u8,
    lengths: [u16; WINDOW],
    partial: Partial,
}
const _: () = {
    assert!(size_of::<Header>() <= HEAD && size_of::<Job>() == 28400);
    assert!(core::mem::offset_of!(Header, ids) == 112);
    assert!(core::mem::offset_of!(Header, previous) == 368);
    assert!(core::mem::offset_of!(Header, mode) == 372);
    assert!(core::mem::offset_of!(Job, kv) == 18448);
    assert!(size_of::<Pair>() == 2048 && size_of::<Cache>() == 186368);
    assert!(BASE == 207872);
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
    let Some((&mode, input)) = input.split_first() else {
        return 20;
    };
    if mode > PREFILL || input.len() % 4 != 0 || input.len() > 4 * MAX {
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
    let consume = continuation && h.mode == PREDICT;
    let n = input.len() / 4 + usize::from(consume);
    // A prefill must leave room for the eventual prediction pass.
    if n > h.cap as usize || previous + n + usize::from(mode == PREFILL) > POSITIONS {
        return 22;
    }
    if n == 0 || n > MAX {
        return 24;
    }
    if consume {
        h.ids[previous] = h.best;
    }
    for (i, bytes) in input.chunks_exact(4).enumerate() {
        let id = u32at(bytes, 0);
        if id >= 151936 {
            return 23;
        }
        h.ids[previous + usize::from(consume) + i] = id as u32;
    }
    let off = (n - 1) * 36;
    let steps = u32at(ROOTS, off + 32);
    if steps <= OUTPUT_FRAMES || steps > 500_000 {
        return 25;
    }
    h.next.copy_from_slice(&ROOTS[off..off + 32]);
    h.n = n as u32;
    h.previous = previous as u32;
    h.mode = mode;
    h.first = h.cursor;
    let extra_attention: usize = (previous..previous + n)
        .map(|p| frames_per_pair(p) - 1)
        .sum();
    let extras = LAYERS * (previous + 6 * extra_attention);
    let skipped = if mode == PREFILL { OUTPUT_FRAMES } else { 0 };
    h.end = h.first + h.n + (steps + extras - skipped) as u32;
    h.seen = 0;
    h.best = 0;
    h.bits = 0;
    h.done = 0;
    h.restore = 0;
    h.head = 0;
    h.frame = 0;
    h.lengths.fill(0);
    emit(&h.next)
}

#[inline(never)]
fn project(
    h: &mut Header,
    j: &mut Job,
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
    linear(j, 22, weights, 0, count, 210);
    for i in 0..count {
        let score = j.y[i];
        if !score.is_finite() {
            return 0;
        }
        if lo + i == 0 || score > f32::from_bits(h.bits) {
            h.best = (lo + i) as u32;
            h.bits = score.to_bits();
        }
        out[16 + i * 4..20 + i * 4].copy_from_slice(&score.to_bits().to_le_bytes());
    }
    h.seen += count as u32;
    out[4..8].copy_from_slice(&(lo as u32).to_le_bytes());
    out[8..12].copy_from_slice(&h.best.to_le_bytes());
    out[12..16].copy_from_slice(&h.bits.to_le_bytes());
    16 + 4 * count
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
    let mut out = [0u8; 800];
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
        // Pair contains only contiguous f32 values. Never cast unaligned
        // instruction data to f32; move its bytes into aligned account storage.
        unsafe {
            ptr::copy_nonoverlapping(
                kv.as_ptr(),
                ptr::addr_of_mut!(cache.prefix[t]).cast::<u8>(),
                kv.len(),
            );
        }
        h.restore -= 1;
        out[4..8].copy_from_slice(&[h.layer, 23, t as u8, 0]);
    } else if h.frame != 0 {
        if p != b"ATT" {
            return 52;
        }
        let (before, after) = jobs.split_at_mut(h.lane as usize);
        let j = &mut after[0];
        attention_frame(
            j,
            &cache.prefix[..previous],
            before,
            &mut h.partial,
            h.head as usize,
            h.frame as usize,
        );
        h.frame += 1;
        if h.frame as usize == frames_per_pair(j.pos as usize) {
            h.frame = 0;
        }
        let flag = if h.frame == 0 { h.last } else { 0 };
        out[4..8].copy_from_slice(&[h.layer, 9, h.lane, flag]);
        if flag != 0 {
            out[8..40].copy_from_slice(&checkpoint(j, 9));
            size = 40;
        }
    } else if index < n {
        if !verify_embedding(h.ids[previous + index], p) {
            return 31;
        }
        let j = &mut jobs[index];
        j.pos = (previous + index) as u32;
        embed(j, &p[..864], 0, 6);
        out[4..8].copy_from_slice(&[255, 0, index as u8, 1]);
        out[8..40].copy_from_slice(&checkpoint(j, 0));
        size = 40;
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
                    let j = &mut jobs[n - 1];
                    rms(j, 0, D);
                    for k in 0..6 {
                        pack(j, 2, k, params)
                    }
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
                let k = project(h, &mut jobs[n - 1], lo, count, weights, last, &mut out[8..]);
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
                    attention_frame(j, &cache.prefix[..previous], before, &mut h.partial, lo, 0);
                    if frames_per_pair(j.pos as usize) > 1 {
                        h.layer = l;
                        h.lane = t as u8;
                        h.head = lo as u8;
                        h.frame = 1;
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
                    // K already includes its bias and absolute rotary transform.
                    // V now includes its bias. The pair can be exported until
                    // the next layer overwrites the local lane.
                    cache.hashes[l as usize][previous + t] = digest(slice::from_ref(&j.kv));
                    if t + 1 == n {
                        h.layer = l;
                        h.restore = h.previous as u8;
                    }
                }
                if last && stage != 17 && h.frame == 0 {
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
        if h.frame != 0 || h.restore != 0 {
            return 37;
        }
        if h.mode == PREFILL {
            if h.next != OUTPUT_ROOT || h.seen != 0 || out[4..8] != [27, 20, (n - 1) as u8, 1] {
                return 37;
            }
        } else if h.next != [0; 32] || h.seen != 151936 {
            return 37;
        }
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
        if *job.add(1) != 1 || h.tag != [0; 8] || h.cursor != 0 || h.n != 0 || len < 8 {
            return 5;
        }
        h.cap = ix[1] as u32;
        h.window = ix[2] as u32;
        if h.cap == 0
            || h.cap as usize > MAX
            || h.window == 0
            || h.window as usize > WINDOW
            || size != BASE + h.cap as usize * size_of::<Job>() + h.window as usize * WIRE
        {
            return 6;
        }
        h.owner = owner;
        h.tag = TAG;
        return begin(h, &ix[3..], false);
    }
    if h.tag != TAG
        || owner != h.owner
        || h.cap == 0
        || h.cap as usize > MAX
        || h.n == 0
        || h.n > h.cap
        || h.mode > PREFILL
        || h.previous as usize + h.n as usize > POSITIONS
        || h.window == 0
        || h.window as usize > WINDOW
        || size != BASE + h.cap as usize * size_of::<Job>() + h.window as usize * WIRE
    {
        return 7;
    }
    if len == 1 && (ix[0] == 3 || ix[0] == 5) {
        let mut out = [0u8; 64];
        let mut n = 5;
        if ix[0] == 3 {
            if h.done != 1 || h.mode != PREDICT || h.next != [0; 32] || h.seen != 151936 {
                return 8;
            }
            out[..8].copy_from_slice(&TAG);
            out[8..12].copy_from_slice(&h.best.to_le_bytes());
            out[12..16].copy_from_slice(&h.bits.to_le_bytes());
            out[16..20].copy_from_slice(&h.cursor.to_le_bytes());
            out[20..52].copy_from_slice(&digest(&h.ids[..(h.previous + h.n) as usize]));
            n = 52;
        } else {
            if h.done != 0 && h.mode != PREFILL {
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
