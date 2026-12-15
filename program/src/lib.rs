#![no_std]
// A pulse can advance only the authenticated instruction at the program's cursor.
// The program chooses all continuation IDs. Only the start and append paths take text IDs.
use core::{mem::size_of, ptr, slice};
use solana_define_syscall::definitions::{sol_set_return_data, sol_sha256};
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
const TAG: [u8; 8] = *b"SLMA0051";
const ROOTS: &[u8; 64] = include_bytes!("../generated/roots.bin");
const ROT: &[u8; 32768] = include_bytes!("../generated/rotary.bin");
const EMB: &[u8; 37984] = include_bytes!("../generated/embeddings.bin");
const HEAD: usize = 1024;
const PARAMS: usize = 20480;
const ROW: usize = 2048;
const STRIDE: usize = 28 * ROW;
include!("kernel.rs");
include!("../generated/config.rs");
const BASE: usize = HEAD + PARAMS + size_of::<Job>();
#[repr(C)]
struct State {
    tag: [u8; 8],
    owner: [u8; 32],
    next: [u8; 32],
    pos: u32,  // number of fully evaluated tokens
    step: u32, // 0 for an embedding, otherwise 1-based page number
    offset: u32,
    phase: u32,
    prefill: u32,
    goal: u32,
    done: u32,
    generated: u32,
    seen: u32,
    best: u32,
    bits: u32,
    token: [u32; 65],
    source: [u8; 65],
}
const _: () = assert!(size_of::<State>() <= HEAD && size_of::<Job>() == 250800);
fn emit(b: &[u8]) -> u64 {
    unsafe { sol_set_return_data(b.as_ptr(), b.len() as u64) };
    0
}
fn start_position(h: &mut State) {
    h.step = 0;
    h.phase = 0;
    h.offset = 0;
    h.seen = 0;
    h.best = 0;
    h.bits = 0;
    h.next.copy_from_slice(&ROOTS[32..]);
}

// Consume the cache written by this program only. The runtime supplies no activations.
#[inline(never)]
fn restore(j: &mut Job, cache: &[u8], layer: usize) {
    for i in 0..j.pos as usize {
        let a = i * STRIDE + layer * ROW;
        unsafe {
            ptr::copy_nonoverlapping(cache.as_ptr().add(a), j.keys[i].as_mut_ptr().cast(), 1024);
            ptr::copy_nonoverlapping(
                cache.as_ptr().add(a + 1024),
                j.values[i].as_mut_ptr().cast(),
                1024,
            );
        }
    }
}
fn save(j: &Job, cache: &mut [u8], layer: usize) {
    let i = j.pos as usize;
    let a = i * STRIDE + layer * ROW;
    unsafe {
        ptr::copy_nonoverlapping(j.keys[i].as_ptr().cast(), cache.as_mut_ptr().add(a), 1024);
        ptr::copy_nonoverlapping(
            j.values[i].as_ptr().cast(),
            cache.as_mut_ptr().add(a + 1024),
            1024,
        );
    }
}

#[inline(never)]
fn attention_part(j: &mut Job, h: usize, part: usize) {
    let n = j.pos as usize + 1;
    let chunk = n.div_ceil(32);
    let base = (h / 6) * 128;
    if part < chunk {
        let start = part * 32;
        let stop = (start + 32).min(n);
        for t in start..stop {
            let mut lanes = [0.0f32; 4];
            for k in 0..128 {
                lanes[k & 3] += j.q[h * 128 + k] * j.keys[t][base + k];
            }
            j.up[t] = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) * 0.0883883476483;
        }
        if part + 1 == chunk {
            let mut peak = -1e30f32;
            for &weight in &j.up[..n] {
                if weight > peak {
                    peak = weight;
                }
            }
            let mut den = 0f32;
            for weight in &mut j.up[..n] {
                *weight = exponential(*weight - peak);
                den += *weight;
            }
            j.up[MAX] = 1.0 / den;
        }
    } else {
        let start = (part - chunk) * 32;
        let stop = (start + 32).min(n);
        for k in 0..128 {
            let i = h * 128 + k;
            let mut z = if start == 0 { 0.0 } else { j.y[i] };
            for t in start..stop {
                z += j.up[t] * j.values[t][base + k];
            }
            j.y[i] = if stop == n { z * j.up[MAX] } else { z };
        }
    }
}

#[inline(never)]
fn project(
    h: &mut State,
    j: &mut Job,
    weights: &[u8],
    lo: usize,
    count: usize,
    out: &mut [u8],
) -> bool {
    if count == 0
        || count > 116
        || lo != h.seen as usize
        || lo + count > 151936
        || weights.len() != count * 1260
    {
        return false;
    }
    linear(j, 22, weights, 0, count, 210);
    for i in 0..count {
        let value = j.y[i];
        if !value.is_finite() {
            return false;
        }
        if lo + i == 0 || value > f32::from_bits(h.bits) {
            h.best = (lo + i) as u32;
            h.bits = value.to_bits();
        }
        out[12 + i * 4..16 + i * 4].copy_from_slice(&value.to_bits().to_le_bytes());
    }
    h.seen += count as u32;
    out[..4].copy_from_slice(&(lo as u32).to_le_bytes());
    out[4..8].copy_from_slice(&h.best.to_le_bytes());
    out[8..12].copy_from_slice(&h.bits.to_le_bytes());
    true
}

#[inline(never)]
fn pulse(
    h: &mut State,
    j: &mut Job,
    params: &mut [u8],
    cache: &mut [u8],
    bank: &[u8],
    ix: &[u8],
) -> u64 {
    if ix.len() != 6 || ix[1] as u32 != h.pos || h.done != 0 || h.pos >= h.goal {
        return 12;
    }
    let pos = h.pos as usize;
    let id = h.token[pos] as usize;
    let mut out = [0u8; 512];
    out[0] = 51;
    out[1] = h.pos as u8;
    out[5] = h.phase as u8;
    out[6] = h.source[pos];
    out[8..12].copy_from_slice(&h.step.to_le_bytes());
    out[12..16].copy_from_slice(&h.token[pos].to_le_bytes());
    let mut length = 16;
    if h.step == 0 {
        let k = id / 128;
        if id >= 151936 || bank.len() != 128 * 864 || digest(bank) != EMB[k * 32..k * 32 + 32] {
            return 13;
        }
        j.pos = h.pos;
        let a = (id % 128) * 864;
        embed(j, &bank[a..a + 864], 0, 6);
        out[2] = 255;
        out[4] = 1;
        out[16..48].copy_from_slice(&checkpoint(j, 0));
        out[48] = 1;
        h.step = 1;
        return emit(&out[..49]);
    }
    let a = h.offset as usize;
    if a + 4 > bank.len() {
        return 14;
    }
    let n = u32at(bank, a);
    if !(44..=154394).contains(&n) || a + n + 4 > bank.len() {
        return 15;
    }
    let p = &bank[a + 4..a + 4 + n];
    if digest(p) != h.next {
        return 16;
    }
    let layer = p[32] as usize;
    let stage = p[33];
    let last = p[35] == 1;
    let lo = u32at(p, 36);
    let count = u16at(p, 40);
    let weights = &p[44..];
    out[2] = p[32];
    out[3] = stage;
    match stage {
        0 => {
            if weights.len() != PARAMS || layer >= 28 {
                return 17;
            }
            params.copy_from_slice(weights);
            restore(j, cache, layer);
        }
        1..=20 => {
            if stage == 9 && pos >= 10 {
                let parts = if pos < 20 {
                    1
                } else {
                    2 * (pos + 1).div_ceil(32)
                };
                let slot = h.phase as usize;
                let head = lo + slot / parts;
                if parts == 1 {
                    attention(j, head)
                } else {
                    attention_part(j, head, slot % parts)
                }
                h.phase += 1;
                if (h.phase as usize) < parts * count {
                    out[16] = 1;
                    return emit(&out[..17]);
                }
            } else {
                apply(j, stage, lo, count, weights, params, p[34] as usize);
            }
            if stage == 8 && last {
                save(j, cache, layer)
            }
            if last {
                out[4] = 1;
                out[16..48].copy_from_slice(&checkpoint(j, stage));
                length = 48;
            }
        }
        21 => {
            if weights.len() != D * 4 || h.pos + 1 < h.prefill {
                return 18;
            }
            params[..D * 4].copy_from_slice(weights);
            rms(j, 0, D);
            for k in 0..6 {
                pack(j, 2, k, params);
            }
        }
        22 => {
            if !project(h, j, weights, lo, count, &mut out[16..]) {
                return 19;
            }
            length = 28 + 4 * count;
            if last {
                if h.seen != 151936 || p[..32] != [0; 32] || h.step != FINAL_PAGE {
                    return 20;
                }
                // This is the only assignment to a generated token. The next
                // embedding lookup consumes this exact program-selected ID.
                h.token[pos + 1] = h.best;
                h.source[pos + 1] = 1;
                h.generated += 1;
                out[4] = 2;
            }
        }
        _ => return 21,
    }
    h.next.copy_from_slice(&p[..32]);
    h.offset = if a + n + 4 == bank.len() {
        0
    } else {
        (a + n + 4) as u32
    };
    h.step += 1;
    h.phase = 0;
    if out[4] == 2 || (layer == 27 && stage == 20 && last && h.pos + 1 < h.prefill) {
        h.pos += 1;
        if h.pos == h.goal || (out[4] == 2 && h.best >= 151643) {
            h.done = 1;
            out[7] = 1
        }
        start_position(h);
    }
    out[length] = 1;
    emit(&out[..length + 1])
}

unsafe fn key(p: *const u8) -> [u8; 32] {
    p.cast::<[u8; 32]>().read_unaligned()
}
unsafe fn num(p: *const u8) -> u64 {
    p.cast::<u64>().read_unaligned()
}
#[no_mangle]
pub unsafe extern "C" fn entrypoint(p: *mut u8) -> u64 {
    if num(p) != 3 {
        return 1;
    }
    let job = p.add(8);
    let size = num(job.add(80)) as usize;
    if *job != 255
        || *job.add(2) != 1
        || *job.add(3) != 0
        || size < BASE + STRIDE
        || size > BASE + MAX * STRIDE
        || (size - BASE) % STRIDE != 0
    {
        return 2;
    }
    let capacity = (size - BASE) / STRIDE;
    let who = job.add(96 + size + 10240);
    if *who != 255
        || *who.add(1) != 1
        || *who.add(2) != 1
        || *who.add(3) != 0
        || num(who.add(80)) != 0
    {
        return 3;
    }
    let wt = who.add(96 + 10240);
    if *wt != 255 || *wt.add(2) != 0 || *wt.add(3) != 0 {
        return 4;
    }
    let len = num(wt.add(80)) as usize;
    if len > 10485760 {
        return 5;
    }
    let payload = wt.add(96 + 10240 + ((len + 7) & !7));
    let n = num(payload) as usize;
    if n == 0 || n > 258 || key(payload.add(8 + n)) != key(job.add(40)) {
        return 6;
    }
    let ix = slice::from_raw_parts(payload.add(8), n);
    let owner = key(who.add(8));
    let a = job.add(88);
    let h = &mut *a.cast::<State>();
    if ix[0] == 0 {
        if *job.add(1) != 1 || h.tag != [0; 8] || h.pos != 0 || h.step != 0 || n < 6 || n % 4 != 2 {
            return 7;
        }
        let count = (n - 2) / 4;
        if ix[1] == 0 || count + ix[1] as usize > capacity + 1 {
            return 8;
        }
        for k in 0..count {
            let id = u32at(ix, 2 + 4 * k);
            if id >= 151936 {
                return 9;
            }
            h.token[k] = id as u32;
        }
        h.prefill = count as u32;
        h.goal = count as u32 + ix[1] as u32 - 1;
        h.tag = TAG;
        h.owner = owner;
        start_position(h);
        return emit(ix);
    }
    if h.tag != TAG || h.owner != owner {
        return 10;
    }
    match ix[0] {
        1 => pulse(
            h,
            &mut *a.add(HEAD + PARAMS).cast::<Job>(),
            slice::from_raw_parts_mut(a.add(HEAD), PARAMS),
            slice::from_raw_parts_mut(a.add(BASE), size - BASE),
            slice::from_raw_parts(wt.add(88), len),
            ix,
        ),
        3 if n >= 3 && n % 4 == 3 && h.done == 1 && ix[1] as u32 == h.pos && ix[2] > 0 => {
            let count = (n - 3) / 4;
            if h.pos as usize + count + ix[2] as usize > capacity {
                return 8;
            }
            for k in 0..count {
                let id = u32at(ix, 3 + 4 * k);
                if id >= 151936 {
                    return 9;
                }
                // Preserve the pending winner before appending the next user's words.
                h.token[h.pos as usize + 1 + k] = id as u32;
            }
            h.prefill = h.pos + count as u32 + 1;
            h.goal = h.pos + count as u32 + ix[2] as u32;
            h.done = 0;
            emit(ix)
        }
        2 | 4 if n == 1 => {
            if ix[0] == 2 && h.done != 1 {
                return 22;
            }
            if ix[0] == 4 && h.done != 0 {
                return 23;
            }
            let Some(rest) = num(who.add(72)).checked_add(num(job.add(72))) else {
                return 24;
            };
            let mut out = [0u8; 352];
            out[..8].copy_from_slice(&TAG);
            out[8] = ix[0];
            out[9] = h.pos as u8;
            out[10] = h.generated as u8;
            for k in 0..=h.pos as usize {
                out[11 + k * 5] = h.source[k];
                out[12 + k * 5..16 + k * 5].copy_from_slice(&h.token[k].to_le_bytes());
            }
            let end = 16 + h.pos as usize * 5;
            out[end] = 1;
            ptr::write(job.add(72).cast(), 0u64);
            ptr::write(who.add(72).cast(), rest);
            h.tag = [0; 8];
            emit(&out[..end + 1])
        }
        _ => 11,
    }
}
